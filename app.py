"""Sarashina 医療QA チャット（Streamlit版）
質問を入力すると、学習済みモデルがそのまま自然な文章で答えるシンプルなチャットアプリ。"""
import os
import re
import threading

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = "hayato-kitano/sarashina2.2-0.5b-medqa-ja"
MAX_NEW_TOKENS = 384
HISTORY_TURNS = 2   # 直前の何往復ぶんを文脈としてモデルに渡すか

# 学習時のシステムプロンプト（「診断・処方…は行いません」）を使うと、ふつうの健康相談まで
# 断ってしまうため、自然に答えるよう促すやわらかいプロンプトにしている。
SYSTEM = ("あなたは親切で物知りなアシスタントです。質問には日本語で、わかりやすく自然に答えてください。"
          "健康や医療についての質問には一般的な情報として答え、必要に応じて医療機関の受診を勧めてください。")
# モデルが学習で覚えた「お断り文」「根拠なし文」の書き出し。ガードに当たらない質問では出させない。
BLOCKED_PHRASES = ["申し訳ありません", "申し訳ございません", "申し訳ない", "お答えできません", "提示された文書",
                   "私はAI", "AIであり", "AIとして"]
BLOCKED_PREFIXES = ["申"]  # 「申」で始まる語彙は単独でも出さない（「申し訳ないが」など言い回しの揺れ対策）
REFUSAL = ("申し訳ありませんが、診断・処方・個別の治療判断に関するご質問にはお答えできません。"
           "症状やお薬についてのご相談は、医師・薬剤師など医療機関にご相談ください。")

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

st.set_page_config(page_title="Sarashina 医療QA", page_icon="🩺", layout="centered")
# Streamlit Community Cloud はCPU 2コアまで。os.cpu_count() はホスト全体のコア数を返すことがあり、
# スレッドを作りすぎると逆に遅くなるため上限を設ける（環境変数 NUM_THREADS で変更可）。
torch.set_num_threads(int(os.environ.get("NUM_THREADS", min(2, os.cpu_count() or 1))))


@st.cache_resource(show_spinner="モデルを読み込んでいます（初回のみ1分ほどかかります）…")
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if torch.cuda.is_available():
        model = model.to("cuda")
    bad = [ids for ids in tok(BLOCKED_PHRASES, add_special_tokens=False)["input_ids"] if ids]
    for tid in range(len(tok)):
        piece = tok.decode([tid]).strip()
        if piece and any(piece.startswith(b) for b in BLOCKED_PREFIXES):
            bad.append([tid])
    return tok, model.eval(), bad


def stream_answer(tok, model, bad, history, question):
    msgs = [{"role": "system", "content": SYSTEM}]
    for m in history[-HISTORY_TURNS * 2:]:
        if m["content"] == REFUSAL:
            continue
        msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": question})
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                     return_dict=True).to(model.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kw = dict(**inputs, streamer=streamer, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
              repetition_penalty=1.1, bad_words_ids=bad,
              pad_token_id=tok.eos_token_id)
    threading.Thread(target=model.generate, kwargs=kw).start()
    yield from streamer


# ---- 画面 ----
st.title("Sarashina QA チャット")
st.caption("気になることを質問すると、医療QAで学習した小さな言語モデル（0.5B）が答えます。研究用のデモです。")

tok, model, bad = load_model()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("質問を入力してください（例：風邪をひいたときはどうすればいいですか？）"):
    question = question.strip()
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if any(p.search(question) for p in GUARD):
            answer = REFUSAL
            st.markdown(answer)
        else:
            box = st.empty()
            box.markdown("考えています…")
            answer = ""
            for piece in stream_answer(tok, model, bad, history, question):
                answer += piece
                box.markdown(answer + " ▍")
            answer = answer.strip()
            box.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

if st.session_state.messages:
    if st.button("会話をリセット"):
        st.session_state.messages = []
        st.rerun()

st.caption("回答は誤っていることがあります。診断・処方・治療の判断には使えません。")
