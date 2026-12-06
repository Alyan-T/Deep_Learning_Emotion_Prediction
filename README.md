# Urdu Podcast Emotion Analyzer

A Streamlit web app that predicts the emotion of every clip in a transcribed Urdu podcast episode and shows how emotions change over the episode.

Built for the Deep Learning course project *Emotion, Genre, and Time Trends in Podcasts* (BS Computer Science).

**Live app:** _add the Streamlit link here_

## What it does

1. The user uploads a CSV file of a transcribed episode.
2. The app checks the columns and shows a clear error message if a required column is missing.
3. Each transcript is converted to a text embedding with a multilingual encoder.
4. A trained classifier predicts one of 12 emotions for each clip.
5. The app displays:
   - a table of predictions with confidence scores (downloadable as CSV),
   - the emotion distribution (table and bar chart),
   - the share of each emotion in every 5-minute bin,
   - a per-clip timeline of the episode.

Predictions are computed once per uploaded file and then cached, and the model is loaded only once per session.

## Input format

| Column | Required | Description |
|---|---|---|
| `start_s` | Yes | Start time of the clip in seconds from the start of the episode |
| `transcript` | Yes | Urdu transcript of the clip (a column named `human_transcript` is also accepted) |
| `segment_id` | No | Clip number |
| `speaker` | No | Speaker label |

## Emotions

neutral, happy, sad, anger, fear, surprise, disgust, contempt, sarcastic, excited, sympathetic, hopeful

## Model

- **Text encoder:** `intfloat/multilingual-e5-base` (mean pooling, maximum 192 tokens). It is downloaded from the Hugging Face Hub on the first run (about 1 GB) and cached.
- **Classifier:** a PyTorch MLP (one hidden layer of 512 units) trained on frozen embeddings with human emotion labels, using class-weighted cross-entropy and early stopping.
- **Training data:** about 48,500 clips from 298 episodes. Training and testing used separate episodes (split by episode, never by clip).

### Performance

Measured on human labels of held-out episodes (12 classes, mean and standard deviation over 3 seeds):

| Metric | Value |
|---|---|
| Macro-F1 | 0.159 ± 0.014 |
| Unweighted average recall (UAR) | 0.226 ± 0.005 |

The task is hard for a text-only model: many emotions depend on tone of voice, and neutral clips make up about 61% of the labels. Use the predictions as an indication of trends over an episode rather than as exact per-clip labels.

## Project structure

```
app.py               Streamlit interface and prediction code
app_utils.py         Column checks and helper functions (no model code)
requirements.txt     Python packages
app/
  config.json        Encoder name, pooling, class list
  emotion_model.pt   Trained classifier weights (small file)
```

No data, audio files or labels are stored in this repository.

## Run locally

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the address shown in the terminal (usually http://localhost:8501) and upload a CSV file.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (public).
2. Open https://share.streamlit.io and sign in with GitHub.
3. Choose **Create app**, select this repository, branch `main` and main file `app.py`, then deploy.

The first start takes a few minutes because the packages are installed and the encoder is downloaded. If the free tier runs out of memory, run the app from Google Colab through a free tunnel instead.

## Limitations

- The model uses text only; it cannot hear tone of voice, which matters for emotions such as sarcasm or excitement.
- Rare emotions (for example fear and disgust) are predicted much less reliably than neutral, happy or anger.
- Transcripts with recognition errors or repeated words reduce prediction quality.
- Predictions describe the speaker's words, not a judgement about the speaker's views.

## Data use

The podcast audio and annotated data come from the course dataset and are not redistributed. Only code and trained model weights are included here.

## Authors

M. Alyan Tariq, Sanial

