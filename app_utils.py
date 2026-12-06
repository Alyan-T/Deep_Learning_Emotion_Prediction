"""Pure helpers (no torch / streamlit) so they can be unit-tested."""
import numpy as np
import pandas as pd

REQUIRED = ["start_s", "transcript"]


def use_transcript_alias(df: pd.DataFrame):
    """The cleaned project CSVs call the text column 'human_transcript'. If 'transcript' is missing but
    'human_transcript' exists, use it as the transcript. Returns (table, True if the alias was used)."""
    if "transcript" not in df.columns and "human_transcript" in df.columns:
        return df.rename(columns={"human_transcript": "transcript"}), True
    return df, False


def validate_columns(df: pd.DataFrame):
    """Return (ok, message). The message lists every missing column."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return False, (f"Missing required column(s): {', '.join(missing)}. "
                       f"Your file has: {', '.join(map(str, df.columns)) or '(no columns)'}. "
                       f"Required: {', '.join(REQUIRED)} (a 'human_transcript' column is also accepted instead of 'transcript').")
    if len(df) == 0:
        return False, "The file has no rows."
    if pd.to_numeric(df["start_s"], errors="coerce").isna().all():
        return False, "Column 'start_s' must contain numbers (seconds from the start of the episode)."
    return True, ""


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["start_s"] = pd.to_numeric(d["start_s"], errors="coerce")
    d = d.dropna(subset=["start_s"]).sort_values("start_s").reset_index(drop=True)
    d["transcript"] = d["transcript"].fillna("").astype(str).str.strip()
    d["minute"] = d["start_s"] / 60.0
    d["bin"] = (d["start_s"] // 300).astype(int)
    return d


def bin_shares(pred, bins, classes) -> pd.DataFrame:
    """Share of each emotion in every 5-minute bin (each row sums to 1).
    Every emotion in `classes` gets a column, even if it was never predicted (its share is 0)."""
    classes = list(classes)
    table = pd.DataFrame({"bin": np.asarray(bins), "emotion": np.asarray(pred)})
    counts = table.groupby(["bin", "emotion"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=classes, fill_value=0)          # add the missing emotions as zero columns
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares.index = [f"{int(b) * 5}-{int(b) * 5 + 5}" for b in shares.index]
    shares.index.name = "minutes"
    shares.columns.name = None
    return shares


def emotion_summary(pred, classes) -> pd.DataFrame:
    """Table with the number of clips and the share of every emotion, most common first."""
    counts = pd.Series(list(pred)).value_counts().reindex(list(classes), fill_value=0)
    table = pd.DataFrame({"emotion": counts.index, "clips": counts.values})
    table["share"] = (table["clips"] / max(int(table["clips"].sum()), 1)).round(4)
    return table.sort_values("clips", ascending=False, kind="stable").reset_index(drop=True)
