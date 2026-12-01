# Sarashina 医療QA チャット（Streamlit）

医学の質問を入力すると、[sarashina2.2-0.5b-medqa-ja](https://huggingface.co/hayato-kitano/sarashina2.2-0.5b-medqa-ja)（Sarashina2.2-0.5B-Instruct を ApolloCorpus-ja で LoRA 学習したモデル）が、そのまま自然な文章で答えるシンプルなチャットアプリです。直前の2往復までを文脈として使うので、続けて質問することもできます。

> [!WARNING]
> 研究・検証用のデモです。**診断・処方・個別の治療判断には使用できません。** 回答は誤っていることがあります。症状や薬の相談は医療機関にご相談ください。

- 無料CPUで動作しているため、回答まで数十秒かかることがあります。初回起動時はモデルのダウンロードで1分ほどかかります。
- 個人の症状や薬の飲み方など、診断・処方にあたる質問にはお答えしません。

## ローカルで動かす

```bash
pip install -r requirements.txt
streamlit run app.py
```
