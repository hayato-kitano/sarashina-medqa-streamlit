# Sarashina QA チャット（Streamlit）

気になることを質問すると、[sarashina2.2-0.5b-medqa-ja](https://huggingface.co/hayato-kitano/sarashina2.2-0.5b-medqa-ja)（Sarashina2.2-0.5B-Instruct を ApolloCorpus-ja で LoRA 学習したモデル）が自然な文章で答えるシンプルなチャットアプリです。直前の2往復までを文脈として使うので、続けて質問することもできます。

> [!WARNING]
> 研究・検証用のデモです。**診断・処方・個別の治療判断には使用できません。** 回答は誤っていることがあります。症状や薬の相談は医療機関にご相談ください。

- 学習時に覚えた「お答えできません」という定型のお断り文が、ふつうの健康相談にまで出てしまうため、アプリでは書き出しを抑えて自然に答えるようにしています（個人の診断・処方にあたる質問だけは、別のルールでお断りします）。
- 無料CPUで動作しているため、回答まで20〜40秒ほどかかります。初回起動時はモデルのダウンロードで1分ほどかかります。

## ローカルで動かす

```bash
pip install -r requirements.txt
streamlit run app.py
```
