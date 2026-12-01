# Sarashina 医療QA デモ（LoRA＋RAG・Streamlit）

[sarashina2.2-0.5b-medqa-ja](https://huggingface.co/hayato-kitano/sarashina2.2-0.5b-medqa-ja) を使ったシンプルなデモです。質問を入力すると、知識ベースから参考文書を検索し、その内容だけを根拠に `[1]` のような出典番号つきで回答します。回答の下に、参照した文書（本文、出典、検索スコア）を表示します。

> [!WARNING]
> 研究・検証用のデモです。**診断・処方・個別の治療判断には使用できません。** 回答は誤っていることがあります。症状や薬の相談は医療機関にご相談ください。

- 知識ベース：[sarashina2.2-0.5b-medqa-ja-kb](https://huggingface.co/datasets/hayato-kitano/sarashina2.2-0.5b-medqa-ja-kb)（ApolloCorpus-ja 由来、約42,700チャンク）
- 検索：キーワード検索（文字bigram BM25）＋リランカー（japanese-reranker-cross-encoder-small-v1）
  - Streamlit Community Cloud の無料枠（メモリ約2.7GB）に収めるため、既定ではベクトル検索（ruri-v3-310m）を省いています。メモリに余裕がある環境では環境変数 `USE_DENSE=1` で併用できます。
- 無料CPUで動作しているため、回答まで数十秒〜1分ほどかかります。初回起動時はモデルのダウンロードで数分かかります。

## ローカルで動かす

```bash
pip install -r requirements.txt
streamlit run app.py
```
