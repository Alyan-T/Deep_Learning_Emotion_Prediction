"""Urdu Podcast Emotion Analyzer (Streamlit app).

What the app does, step by step:
  1. The user uploads a CSV with the columns start_s and transcript.
  2. We check the columns and show a clear error if one is missing.
  3. Every transcript is turned into 768 numbers with the same encoder used in training (an embedding).
  4. Our saved classifier predicts one of 12 emotions for each clip (done once per file, then remembered).
  5. We show summary numbers, a table (downloadable), the emotion distribution, a trend graph per
     5-minute bin, and two per-clip timelines.
"""
import hashlib
import io
import json
import os
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from app_utils import bin_shares, emotion_summary, prepare, use_transcript_alias, validate_columns

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
# The model files may be in a sub-folder called "app" or right next to app.py
if os.path.exists(os.path.join(APP_FOLDER, "app", "config.json")):
    MODEL_FOLDER = os.path.join(APP_FOLDER, "app")
else:
    MODEL_FOLDER = APP_FOLDER

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", layout="wide")

# One fixed colour per emotion, so every chart uses the same colours
EMOTION_COLORS = {
    "neutral": "#9ca3af", "happy": "#facc15", "sad": "#3b82f6", "anger": "#ef4444",
    "fear": "#8b5cf6", "surprise": "#f97316", "disgust": "#16a34a", "contempt": "#b91c1c",
    "sarcastic": "#ec4899", "excited": "#06b6d4", "sympathetic": "#14b8a6", "hopeful": "#84cc16",
}


class Classifier(nn.Module):
    """Same network as in the training notebook (it must match, or the saved weights will not load)."""

    def __init__(self, n_inputs, n_classes, kind="mlp", hidden_size=512, dropout=0.3):
        super().__init__()
        if kind == "lr":
            self.layers = nn.Linear(n_inputs, n_classes)
        else:
            self.layers = nn.Sequential(nn.Dropout(0.1), nn.Linear(n_inputs, hidden_size), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(hidden_size, n_classes))

    def forward(self, x):
        return self.layers(x)


def read_settings():
    """Read config.json (cheap). Returns None if the model files are missing."""
    path = os.path.join(MODEL_FOLDER, "config.json")
    if not os.path.exists(path):
        return None
    return json.load(open(path, encoding="utf-8"))


@st.cache_resource(show_spinner="Loading the model (only the first time)...")
def load_model():
    """Load the classifier and the text encoder once. st.cache_resource keeps them in memory between runs."""
    settings = read_settings()
    checkpoint = torch.load(os.path.join(MODEL_FOLDER, "emotion_model.pt"), map_location="cpu")

    classifier = Classifier(checkpoint["mu"].shape[0], checkpoint["n_cls"], checkpoint["kind"], checkpoint["hidden"])
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier.eval()

    tokenizer = AutoTokenizer.from_pretrained(settings["encoder"])
    encoder = AutoModel.from_pretrained(settings["encoder"]).eval()
    return settings, checkpoint, classifier, tokenizer, encoder


@torch.no_grad()
def predict_emotions(texts, settings, checkpoint, classifier, tokenizer, encoder, progress_bar, batch_size=16):
    """Return the probability of every emotion for every text."""
    order = np.argsort([len(text) for text in texts])               # similar-length texts together = faster
    embeddings = np.zeros((len(texts), checkpoint["mu"].shape[0]), dtype=np.float32)

    for start in range(0, len(texts), batch_size):
        positions = order[start:start + batch_size]
        batch_texts = [settings["prefix"] + texts[i] for i in positions]
        tokens = tokenizer(batch_texts, padding=True, truncation=True, max_length=settings["max_len"], return_tensors="pt")
        hidden = encoder(**tokens).last_hidden_state

        if settings["pooling"] == "mean":                            # average over the real (non-padding) tokens
            mask = tokens["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        else:                                                        # use the first token only
            pooled = hidden[:, 0]
        embeddings[positions] = pooled.numpy()

        done = min(start + batch_size, len(texts))
        progress_bar.progress(done / len(texts), text=f"Embedding clips {done}/{len(texts)}")

    standardised = (torch.as_tensor(embeddings) - checkpoint["mu"]) / checkpoint["sd"]
    return torch.softmax(classifier(standardised), dim=1).numpy()


# ------------------------------ small display helpers ------------------------------
def show_chart(chart):
    """Show an Altair chart at full width. Tries the new option first, then the old one (older Streamlit)."""
    try:
        st.altair_chart(chart, width="stretch")
    except Exception:
        st.altair_chart(chart, use_container_width=True)


def show_table(table, height=None):
    """Show a table at full width. Tries the new option first, then the old one (older Streamlit)."""
    options = {} if height is None else {"height": height}
    try:
        st.dataframe(table, width="stretch", hide_index=True, **options)
    except Exception:
        st.dataframe(table, use_container_width=True, hide_index=True, **options)


def color_scale(emotions):
    return alt.Scale(domain=list(emotions), range=[EMOTION_COLORS.get(name, "#6b7280") for name in emotions])


def render_results(clips, emotions, seconds):
    """Everything shown after the predictions are ready."""
    summary = emotion_summary(clips["predicted_emotion"], emotions)
    top = summary.iloc[0]
    scale = color_scale(emotions)

    # ---- summary numbers ----
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Clips", f"{len(clips):,}")
    col2.metric("Episode length", f"{clips['start_s'].max() / 60:.0f} min")
    col3.metric("Most common emotion", top["emotion"], f"{top['share']:.0%} of clips", delta_color="off")
    col4.metric("Average confidence", f"{clips['confidence'].mean():.2f}")

    tab_table, tab_dist, tab_trend, tab_time = st.tabs(
        ["Predictions", "Emotion distribution", "Trend over time", "Clip timeline"])

    # ---- 1. table + download ----
    with tab_table:
        columns_to_show = [c for c in ["clip_number", "segment_id", "speaker", "start_s", "minute", "transcript",
                                       "predicted_emotion", "confidence"] if c in clips.columns]
        show_table(clips[columns_to_show], height=420)
        st.download_button("Download predictions (CSV)", clips[columns_to_show].to_csv(index=False).encode("utf-8-sig"),
                           "emotion_predictions.csv", "text/csv")

    # ---- 2. emotion distribution (table + bar chart) ----
    with tab_dist:
        st.subheader("Emotion distribution")
        left, right = st.columns([1, 2])
        with left:
            show_table(summary)
        with right:
            bars = alt.Chart(summary).mark_bar().encode(
                x=alt.X("clips:Q", title="number of clips"),
                y=alt.Y("emotion:N", sort="-x", title=None),
                color=alt.Color("emotion:N", scale=scale, legend=None),
                tooltip=["emotion", "clips", alt.Tooltip("share:Q", format=".1%")],
            ).properties(height=360)
            show_chart(bars)

    # ---- 3. trend: share of each emotion per 5-minute bin ----
    with tab_trend:
        st.subheader("Share of each emotion per 5-minute bin")
        include_neutral = st.checkbox("Include neutral", value=False)
        shares = bin_shares(clips["predicted_emotion"], clips["bin"], emotions)
        emotions_to_plot = [e for e in emotions if include_neutral or e != "neutral"]
        long_table = shares[emotions_to_plot].reset_index().melt("minutes", var_name="emotion", value_name="share")
        trend = alt.Chart(long_table).mark_line(point=True).encode(
            x=alt.X("minutes:N", sort=list(shares.index), title="minutes from start"),
            y=alt.Y("share:Q", title="share of clips", axis=alt.Axis(format="%")),
            color=alt.Color("emotion:N", scale=scale),
            tooltip=["minutes", "emotion", alt.Tooltip("share:Q", format=".1%")],
        ).properties(height=380)
        show_chart(trend)
        with st.expander("Show the numbers"):
            st.dataframe((shares * 100).round(1))

    # ---- 4. per-clip timelines ----
    with tab_time:
        chart_data = clips[["clip_number", "start_s", "minute", "predicted_emotion", "confidence", "text_preview"]]

        st.subheader("Emotion of each clip over the episode")
        timeline = alt.Chart(chart_data).mark_circle(size=60).encode(
            x=alt.X("minute:Q", title="minutes from start"),
            y=alt.Y("predicted_emotion:N", sort=list(emotions), title=None),
            color=alt.Color("predicted_emotion:N", scale=scale, legend=None),
            opacity=alt.Opacity("confidence:Q", scale=alt.Scale(domain=[0, 1], range=[0.3, 1])),
            tooltip=["clip_number", "minute", "predicted_emotion", "confidence", "text_preview"],
        ).properties(height=340)
        show_chart(timeline)

        st.subheader("Predicted emotion for each clip")
        st.caption("Each dot is one clip. Scroll to zoom, drag to move. Hover to read the text.")
        per_clip = alt.Chart(chart_data).mark_circle(size=70).encode(
            x=alt.X("start_s:Q", title="Episode time (seconds)"),
            y=alt.Y("clip_number:Q", title="Clip number"),
            color=alt.Color("predicted_emotion:N", scale=scale, legend=alt.Legend(title="Predicted emotion")),
            tooltip=["clip_number", "start_s", "predicted_emotion", "confidence", "text_preview"],
        ).properties(height=380).interactive()
        show_chart(per_clip)

    st.caption(f"Predictions took {seconds:.1f} seconds. Text-only model: the tone of voice is not heard.")


# ------------------------------ the page ------------------------------
def main():
    st.title("Urdu Podcast Emotion Analyzer")
    st.caption("Upload a transcribed episode and the model predicts one of 12 emotions for every clip. "
               "Your file is processed in memory and not stored.")

    settings_info = read_settings()
    with st.sidebar:
        st.header("How to use")
        st.markdown("1. Upload a CSV file.\n2. Wait for the progress bar.\n3. Explore the tabs and download the table.")
        st.markdown("**Required columns**\n- `start_s` (seconds from the start)\n- `transcript` (or `human_transcript`)")
        st.markdown("**Optional:** `segment_id`, `speaker`")
        st.divider()
        if settings_info is None:
            st.warning("Model files not found.")
        else:
            st.caption(f"Model: {settings_info['model_name']}\n\nEncoder: {settings_info['encoder']}")

    uploaded = st.file_uploader("Episode CSV", type=["csv"])
    if uploaded is None:
        st.info("Waiting for a CSV file. Drag and drop one above.")
        return

    # Predict only once per file. Clicking a checkbox or a tab reruns this script, but the result is remembered.
    file_bytes = uploaded.getvalue()
    file_key = hashlib.md5(file_bytes).hexdigest()
    if st.session_state.get("file_key") != file_key:
        try:
            raw_table = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
        except Exception as error:
            st.error(f"Could not read the file as a CSV: {error}")
            return

        raw_table, used_alias = use_transcript_alias(raw_table)       # accept 'human_transcript' in place of 'transcript'
        columns_ok, error_message = validate_columns(raw_table)
        if not columns_ok:
            st.error(error_message)
            return

        if settings_info is None:
            st.error("Model files not found. Run the notebook up to Section 12 and copy config.json and "
                     f"emotion_model.pt into: {MODEL_FOLDER}")
            return

        settings, checkpoint, classifier, tokenizer, encoder = load_model()
        emotions = settings["classes"]
        clips = prepare(raw_table)
        clips["clip_number"] = np.arange(1, len(clips) + 1)
        clips["text_preview"] = clips["transcript"].str.slice(0, 140)

        started = time.time()
        progress_bar = st.progress(0.0, text="Starting...")
        probabilities = predict_emotions(clips["transcript"].tolist(), settings, checkpoint, classifier,
                                         tokenizer, encoder, progress_bar)
        progress_bar.empty()

        clips["predicted_emotion"] = [emotions[i] for i in probabilities.argmax(axis=1)]
        clips["confidence"] = probabilities.max(axis=1).round(3)
        st.session_state.update(file_key=file_key, clips=clips, emotions=emotions,
                                seconds=time.time() - started, used_alias=used_alias)

    if st.session_state["used_alias"]:
        st.info("Column 'transcript' not found, so the column 'human_transcript' is used as the transcript.")
    st.success(f"Processed {len(st.session_state['clips'])} clips.")
    render_results(st.session_state["clips"], st.session_state["emotions"], st.session_state["seconds"])


main()
