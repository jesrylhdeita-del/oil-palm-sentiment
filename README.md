# Oil Palm Farmers' Sentiment Analysis Dashboard

Sentiment analysis (VADER + Cebuano lexicon) of oil palm farmers' responses on the
Department of Agriculture's benefits, Bunawan, Agusan del Sur. Built with Python and Streamlit.

## Deploy on Streamlit Community Cloud (free)

1. Sign in to https://github.com with the group's own account (create one if needed).
2. Click **+ > New repository**. Name it `oil-palm-sentiment`, set it to **Public**, then click **Create repository**.
3. Click **uploading an existing file**. Drag **all** the contents of this folder
   (`app.py`, `sentiment.py`, `requirements.txt`, `README.md`, and the `data` folder) into the page.
   Then click **Commit changes**.
4. Go to https://share.streamlit.io and click **Continue with GitHub**, using the same account.
5. Click **Create app**, then choose **Deploy a public app from GitHub**:
   - Repository: `<your-account>/oil-palm-sentiment`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: type a name, e.g. `oil-palm-sentiment-bunawan`
6. Click **Deploy**. The first build takes about 2–5 minutes.
   The dashboard will then be at `https://<app-url>.streamlit.app`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
