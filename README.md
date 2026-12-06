# Urdu Podcast Emotion Analyzer (Streamlit)

Files in this folder: `app.py`, `app_utils.py`, `requirements.txt`, `.gitignore`, and (copied from the notebook's `outputs/app/` folder)
`emotion_model.pt` and `config.json`. **Do not add any CSV, audio or labels** (course data rule).

## Deploy on Streamlit Community Cloud (public link)
1. Create a *public* GitHub repo with only the files above.
2. share.streamlit.io -> New app -> pick the repo, branch, `app.py` -> Deploy.
3. The encoder is downloaded from the Hugging Face hub on the first run, then cached. The free tier has limited RAM (about 2.5 GB), and a base encoder in fp32 is about 1.1 GB, so it normally fits. If it does not, use the Colab route.

## Alternative: run from Colab with a free tunnel
```python
!pip -q install streamlit transformers altair
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
# upload the app folder to /content/app first
!streamlit run /content/app/app.py --server.port 8501 &>/dev/null &
!./cloudflared tunnel --url http://localhost:8501     # prints a public https://...trycloudflare.com link
```

## Test before the viva
Upload `demo_heldout_episode.csv` (created by the notebook from a held-out episode, kept local). A ~150-clip episode should finish in under 2 minutes on CPU. Take a screenshot for the report. Also upload a CSV without `transcript` to show the error message.
