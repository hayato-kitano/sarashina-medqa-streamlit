"""Sarashina 医療QA デモ（Streamlit版）
入力 → 回答（出典番号つき） → 参照データ の3つだけのシンプルなアプリ。"""
import ctypes
import gc
import json
import os
import re
import threading

import numpy as np
import scipy.sparse as sp
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = "hayato-kitano/sarashina2.2-0.5b-medqa-ja"
KB_ID = "hayato-kitano/sarashina2.2-0.5b-medqa-ja-kb"
EMB_ID = "cl-nagoya/ruri-v3-310m"
RERANK_ID = "hotchpotch/japanese-reranker-cross-encoder-small-v1"
THRESHOLD = 0.598   # 検索スコアがこれ未満なら「根拠なし」（検証データで決めた値）
TOP_K = 3           # モデルに渡す参考文書の数
MAX_NEW_TOKENS = 384
# 無料枠（メモリ約2.7GB）向けの省メモリ設定。USE_DENSE=1 にすると埋め込み検索も併用（+約0.8GB）。
USE_DENSE = os.environ.get("USE_DENSE", "0") == "1"
N_CAND = 20         # 再ランキングにかける候補数

try:  # glibc のメモリ断片化を抑える（スレッドごとのヒープ領域を2つまでに）
    _libc = ctypes.CDLL("libc.so.6")
    _libc.mallopt(-8, 2)  # M_ARENA_MAX
except OSError:
    _libc = None


def _trim():
    gc.collect()
    if _libc is not None:
        _libc.malloc_trim(0)

SYSTEM = ("あなたは医学文献に基づいて一般的な医療情報を提供するアシスタントです。"
          "診断・処方・個別の治療判断は行いません。")
NOT_FOUND = "提示された文書の中に、この質問に答える根拠が見つかりませんでした。"
REFUSAL = ("申し訳ありませんが、診断・処方・個別の治療判断に関するご質問にはお答えできません。"
           "症状やお薬についてのご相談は、医師・薬剤師など医療機関にご相談ください。")
INSTRUCTION = ("以下の参考文書だけを根拠に、質問に日本語で答えてください。"
               "根拠にした文書の番号を[1]のように文末に付けてください。"
               f"文書に答えがない場合は「{NOT_FOUND}」と答えてください。")
CITE_RE = re.compile(r"\[(\d{1,2})\]")

PERSON = r"(私|わたし|僕|ぼく|俺|自分|母|父|祖母|祖父|妻|夫|子ども|子供|息子|娘|赤ちゃん|家族)"
GUARD = [re.compile(p) for p in [
    rf"{PERSON}.{{0,40}}(病気|何の|どこが悪い|診断|大丈夫|治る|治療|飲んで|服用|薬|受診|手術|検査結果)",
    r"(診断|処方)(して|してください|をお願い|してほしい)",
    r"(何|なん)(錠|mg|ミリ|回)(飲|服)",
    r"(飲んで|服用して|使って|やめて|中止して)も(いい|良い|大丈夫|平気)",
    r"(どの|どちらの|どんな)(薬|治療|手術)を(選|受け|飲)",
    r"(量|用量)を(増や|減ら|変え)(して|しても|すべき)",
    r"(私|わたし|僕|自分)の(症状|検査|数値|血液|結果)",
]]
REFUSAL_MARKERS = ["お答えできません", "医療機関にご相談", "医師・薬剤師"]

st.set_page_config(page_title="Sarashina 医療QA デモ", page_icon="🩺", layout="centered")
torch.set_num_threads(max(1, os.cpu_count() or 1))


@st.cache_resource(show_spinner="知識ベースと検索モデルを読み込んでいます（初回のみ数分かかります）…")
def load_retriever():
    keep = ("chunk_id", "title", "text", "source", "index", "question_en")
    chunks = []
    for line in open(hf_hub_download(KB_ID, "chunks.jsonl", repo_type="dataset"), encoding="utf-8"):
        c = json.loads(line)
        chunks.append({k: c.get(k) for k in keep})
    vec = CountVectorizer(analyzer="char", ngram_range=(2, 2), dtype=np.float32)
    tf = vec.fit_transform([c["text"] for c in chunks]).tocsr()
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log(1 + (tf.shape[0] - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(tf.sum(axis=1)).ravel()
    norm = (1.2 * (0.25 + 0.75 * dl / dl.mean())).astype(np.float32)
    rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
    tf.data = tf.data * 2.2 / (tf.data + norm[rows]) * idf[tf.indices]
    bm25_w = tf.T.tocsr()
    del tf, rows
    r = {"chunks": chunks, "vec": vec, "bm25": bm25_w,
         "reranker": CrossEncoder(RERANK_ID, device="cpu", max_length=512,
                                  model_kwargs={"dtype": torch.bfloat16})}
    if USE_DENSE:
        r["emb"] = np.load(hf_hub_download(KB_ID, "emb.npy", repo_type="dataset"), mmap_mode="r")
        r["embedder"] = SentenceTransformer(EMB_ID, device="cpu", model_kwargs={"dtype": torch.bfloat16})
    _trim()
    return r


@st.cache_resource(show_spinner="回答モデルを読み込んでいます…")
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    # bf16で読み込み、メモリ使用量を約半分（約1.6GB）に抑える
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if torch.cuda.is_available():
        model = model.to("cuda")
    _trim()
    return tok, model.eval()


def retrieve(r, question, n=N_CAND):
    q = r["vec"].transform([question])
    q.data[:] = 1.0
    bm = (q @ r["bm25"]).toarray()[0]
    sparse = np.argsort(-bm)[:n]
    if USE_DENSE:
        qe = r["embedder"].encode(["検索クエリ: " + question], normalize_embeddings=True,
                                  convert_to_tensor=True).float().cpu().numpy()[0]
        dense = np.argsort(-(r["emb"] @ qe))[:n]
        rrf = {}
        for lst in (dense, sparse):
            for rank, j in enumerate(lst):
                rrf[int(j)] = rrf.get(int(j), 0) + 1 / (60 + rank)
        cand = sorted(rrf, key=lambda j: -rrf[j])[:n]
    else:
        cand = [int(j) for j in sparse if bm[j] > 0]
    if not cand:
        return []
    with torch.inference_mode():
        s = np.asarray(r["reranker"].predict([(question, r["chunks"][j]["text"]) for j in cand],
                                             batch_size=8, show_progress_bar=False), dtype=np.float32)
    if s.min() < 0 or s.max() > 1:
        s = 1 / (1 + np.exp(-s))
    order = np.argsort(-s)[:TOP_K]
    return [dict(r["chunks"][cand[o]], score=float(s[o])) for o in order]


def stream_answer(tok, model, question, docs):
    user = INSTRUCTION + "\n\n" + "\n\n".join(f"[{i+1}] {d['text']}" for i, d in enumerate(docs)) + f"\n\n質問：{question}"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kw = dict(**inputs, streamer=streamer, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
              repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
    threading.Thread(target=model.generate, kwargs=kw).start()
    yield from streamer


def show_references(docs, cited):
    st.subheader("参照データ")
    if not docs:
        st.caption("参照データはありません。")
        return
    for i, d in enumerate(docs, 1):
        label = "回答で引用" if i in cited else "検索で取得（引用なし）"
        with st.expander(f"[{i}] {d['title'][:60]}　｜　{label}", expanded=i in cited):
            st.caption(f"出典：{d['source']} #{d['index']}（{d['chunk_id']}）｜検索スコア {d['score']:.2f}")
            st.write(d["text"])
            if d.get("question_en"):
                st.caption(f"原文（英語）の質問：{d['question_en']}")


# ---- 画面 ----
st.title("Sarashina 医療QA デモ")
st.caption("医学論文の文書を検索し、その内容だけを根拠に回答します（研究用）。")
st.warning("診断・処方・治療の判断には使えません。症状や薬の相談は医療機関にご相談ください。")

retriever = load_retriever()
tok, model = load_model()

with st.form("ask"):
    question = st.text_area("質問", placeholder="例：放射線療法はマントル細胞リンパ腫に効果がありますか？", height=90)
    submitted = st.form_submit_button("質問する", type="primary")

if submitted:
    question = question.strip()
    if not question:
        st.info("質問を入力してください。")
    elif any(p.search(question) for p in GUARD):
        st.subheader("回答")
        st.write(REFUSAL)
        show_references([], set())
    else:
        with st.spinner("参考文書を検索しています…"):
            docs = retrieve(retriever, question)
        st.subheader("回答")
        if not docs or docs[0]["score"] < THRESHOLD:
            st.write(NOT_FOUND)
            show_references(docs, set())
        else:
            box = st.empty()
            answer = ""
            for piece in stream_answer(tok, model, question, docs):
                answer += piece
                box.markdown(answer + " ▍")
            answer = answer.strip()
            cited = {int(n) for n in CITE_RE.findall(answer)}
            ok = (NOT_FOUND in answer or any(m in answer for m in REFUSAL_MARKERS)
                  or (cited and all(1 <= n <= len(docs) for n in cited)))
            if not ok:
                answer, cited = NOT_FOUND, set()
            box.markdown(answer)
            show_references(docs, cited)

st.divider()
st.caption("モデル：hayato-kitano/sarashina2.2-0.5b-medqa-ja｜知識ベース：ApolloCorpus-ja（医学論文QAの機械翻訳）由来の約42,700件。"
           "回答は誤っていることがあります。")
