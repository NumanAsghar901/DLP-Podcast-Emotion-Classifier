import hashlib
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "phase2_cache" / "streamlit_weights"
CHECKPOINT_PATH = WEIGHTS_DIR / "emotion_classifier.pt"
CONFIG_PATH = WEIGHTS_DIR / "model_config.json"
REQUIRED_COLUMNS = ("start_s",)
TRANSCRIPT_COLUMNS = ("transcript", "human_transcript")
BATCH_SIZE = 16

st.set_page_config(page_title="Podcast Emotion Classifier", layout="wide")


@st.cache_resource
def load_classifier():
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    class EmotionMLP(nn.Module):
        def __init__(self, in_dim: int, num_classes: int, hidden: int, dropout: float):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2),
                nn.LayerNorm(hidden // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.75),
                nn.Linear(hidden // 2, num_classes),
            )

        def forward(self, x):
            return self.net(x)

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Model config not found: {CONFIG_PATH}")

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    tokenizer = AutoTokenizer.from_pretrained(config["encoder_name"])
    encoder = AutoModel.from_pretrained(config["encoder_name"])
    encoder.eval()

    classifier = EmotionMLP(
        in_dim=checkpoint["in_dim"],
        num_classes=checkpoint["num_classes"],
        hidden=checkpoint["hidden"],
        dropout=checkpoint["dropout"],
    )
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier.eval()
    return torch, config, checkpoint, tokenizer, encoder, classifier


def predict_batch(texts: list[str], progress_bar=None) -> tuple[list[str], list[float]]:
    torch, config, checkpoint, tokenizer, encoder, classifier = load_classifier()
    labels = config["id2label"]
    max_length = int(config["max_length"])
    scaler_mean = checkpoint["scaler_mean"]
    scaler_scale = checkpoint["scaler_scale"]

    predictions: list[str] = []
    confidences: list[float] = []
    total = len(texts)

    for start_idx in range(0, total, BATCH_SIZE):
        batch_texts = [t.strip() if t.strip() else " " for t in texts[start_idx : start_idx + BATCH_SIZE]]
        tokens = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        with torch.inference_mode():
            hidden = encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            standardized = (embeddings - scaler_mean) / scaler_scale
            probs = torch.softmax(classifier(standardized), dim=1)
            top_probs, top_ids = probs.max(dim=1)

        for idx_tensor, prob_tensor in zip(top_ids, top_probs):
            predictions.append(labels[str(int(idx_tensor.item()))])
            confidences.append(float(prob_tensor.item()))

        if progress_bar is not None:
            done = min(start_idx + len(batch_texts), total)
            progress_bar.progress(done / total, text=f"Classifying clips: {done}/{total}")

    return predictions, confidences


def format_mmss(seconds: float) -> str:
    total_sec = max(0, int(round(seconds)))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


def validate_and_prepare_df(df: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    transcript_col = next((col for col in TRANSCRIPT_COLUMNS if col in df.columns), None)
    if transcript_col is None:
        missing.append("transcript (or human_transcript)")

    if missing:
        found = ", ".join(map(str, df.columns[:12]))
        if len(df.columns) > 12:
            found += ", ..."
        return None, (
            f"Missing required column(s): {', '.join(missing)}. "
            f"Your CSV must include at least `start_s` and `transcript` (or `human_transcript`). "
            f"Found columns: {found}"
        )

    out = df.copy()
    if transcript_col != "transcript":
        out["transcript"] = out[transcript_col]
    out["start_s"] = pd.to_numeric(out["start_s"], errors="coerce")
    invalid_time = int(out["start_s"].isna().sum())
    if invalid_time == len(out):
        return None, "Column `start_s` has no valid numeric timestamps."
    if invalid_time > 0:
        out = out.dropna(subset=["start_s"])

    out["transcript"] = out["transcript"].fillna("").astype(str)
    out = out.sort_values("start_s", kind="mergesort").reset_index(drop=True)
    if out.empty:
        return None, "The uploaded CSV contains no valid rows to classify."

    return out, None


if not CONFIG_PATH.is_file():
    st.error(f"Model config not found: {CONFIG_PATH}")
    st.stop()

app_config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

st.title("Podcast Emotion Classifier")
st.write(
    "Upload a transcribed podcast episode CSV (with `start_s` and `transcript` columns) "
    "to classify every clip, inspect 5-minute emotion trends, and explore the per-clip timeline."
)
st.caption("The model is cached after first load. On cold start, LaBSE weights download once.")

tab_csv, tab_single = st.tabs(["Episode CSV Analysis", "Single Segment"])

with tab_csv:
    uploaded = st.file_uploader("Upload episode CSV", type=["csv"])

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        file_key = hashlib.md5(raw_bytes).hexdigest()

        try:
            raw_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            st.stop()

        prepared_df, err_msg = validate_and_prepare_df(raw_df)
        if err_msg:
            st.error(err_msg)
            st.stop()

        if st.session_state.get("last_file_key") != file_key:
            progress = st.progress(0.0, text="Loading model (cached after first run)...")
            with st.spinner("Loading LaBSE encoder and emotion classifier..."):
                load_classifier()
            preds, confs = predict_batch(prepared_df["transcript"].tolist(), progress_bar=progress)
            progress.empty()

            result_df = prepared_df.copy()
            result_df["predicted_emotion"] = preds
            result_df["confidence"] = [round(c, 4) for c in confs]
            result_df["start_min"] = result_df["start_s"] / 60.0
            result_df["time_mmss"] = result_df["start_s"].apply(format_mmss)
            result_df["bin_idx"] = (result_df["start_s"].clip(lower=0) // 300).astype(int)
            result_df["time_bin_5m"] = result_df["bin_idx"].apply(lambda b: f"{b * 5}-{(b + 1) * 5} min")

            st.session_state["last_file_key"] = file_key
            st.session_state["last_result_df"] = result_df
        else:
            result_df = st.session_state["last_result_df"]

        # Summary metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Clips", len(result_df))
        duration_min = float(result_df["start_min"].max()) if len(result_df) else 0.0
        col2.metric("Episode Span", f"{duration_min:.1f} min")
        dominant = result_df["predicted_emotion"].mode().iloc[0].title()
        col3.metric("Dominant Emotion", dominant)

        # 1. Emotion trends over 5-minute bins
        st.subheader("Emotion Trends (5-Minute Bins)")
        bin_counts = (
            result_df.groupby(["bin_idx", "time_bin_5m", "predicted_emotion"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        bin_totals = bin_counts.groupby("bin_idx")["count"].transform("sum")
        bin_counts["share"] = bin_counts["count"] / bin_totals
        bin_order = (
            bin_counts[["bin_idx", "time_bin_5m"]]
            .drop_duplicates()
            .sort_values("bin_idx")["time_bin_5m"]
            .tolist()
        )

        trend_chart = (
            alt.Chart(bin_counts)
            .mark_line(point=True)
            .encode(
                x=alt.X("time_bin_5m:N", sort=bin_order, title="5-Minute Bin"),
                y=alt.Y("share:Q", title="Emotion Share", axis=alt.Axis(format="%")),
                color=alt.Color("predicted_emotion:N", title="Emotion"),
                tooltip=[
                    alt.Tooltip("time_bin_5m:N", title="Bin"),
                    alt.Tooltip("predicted_emotion:N", title="Emotion"),
                    alt.Tooltip("share:Q", title="Share", format=".1%"),
                    alt.Tooltip("count:Q", title="Clips"),
                ],
            )
            .properties(height=340)
            .interactive()
        )
        st.altair_chart(trend_chart, use_container_width=True)

        # 2. Per-clip emotion timeline
        st.subheader("Per-Clip Emotion Timeline")
        timeline_df = result_df.copy()
        timeline_df["snippet"] = timeline_df["transcript"].str.slice(0, 120)
        has_end_s = "end_s" in timeline_df.columns and pd.to_numeric(
            timeline_df["end_s"], errors="coerce"
        ).notna().all()

        if has_end_s:
            timeline_df["end_min"] = pd.to_numeric(timeline_df["end_s"], errors="coerce") / 60.0
            timeline_chart = (
                alt.Chart(timeline_df)
                .mark_bar(height=14)
                .encode(
                    x=alt.X("start_min:Q", title="Time (minutes)"),
                    x2="end_min:Q",
                    y=alt.Y("predicted_emotion:N", title="Emotion"),
                    color=alt.Color("predicted_emotion:N", legend=None),
                    tooltip=[
                        alt.Tooltip("time_mmss:N", title="Start"),
                        alt.Tooltip("predicted_emotion:N", title="Emotion"),
                        alt.Tooltip("confidence:Q", title="Confidence", format=".2%"),
                        alt.Tooltip("snippet:N", title="Transcript"),
                    ],
                )
                .properties(height=340)
                .interactive()
            )
        else:
            timeline_chart = (
                alt.Chart(timeline_df)
                .mark_circle(size=75)
                .encode(
                    x=alt.X("start_min:Q", title="Time (minutes)"),
                    y=alt.Y("predicted_emotion:N", title="Emotion"),
                    color=alt.Color("predicted_emotion:N", legend=None),
                    tooltip=[
                        alt.Tooltip("time_mmss:N", title="Start"),
                        alt.Tooltip("predicted_emotion:N", title="Emotion"),
                        alt.Tooltip("confidence:Q", title="Confidence", format=".2%"),
                        alt.Tooltip("snippet:N", title="Transcript"),
                    ],
                )
                .properties(height=340)
                .interactive()
            )
        st.altair_chart(timeline_chart, use_container_width=True)

        # 3. Predictions table + CSV download
        st.subheader("Clip Predictions")
        preferred_cols = [
            c
            for c in ("segment_id", "speaker", "start_s", "end_s", "time_mmss", "time_bin_5m", "predicted_emotion", "confidence", "transcript")
            if c in result_df.columns
        ]
        other_cols = [c for c in result_df.columns if c not in preferred_cols and c not in ("bin_idx", "start_min")]
        display_df = result_df[preferred_cols + other_cols]

        st.dataframe(display_df, use_container_width=True)
        csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
        out_name = f"{Path(uploaded.name).stem}_emotions.csv"
        st.download_button(
            label="Download predictions as CSV",
            data=csv_bytes,
            file_name=out_name,
            mime="text/csv",
            type="primary",
        )

with tab_single:
    text = st.text_area("Transcript segment", height=160, placeholder="Type or paste a segment...")
    if st.button("Classify emotion", type="primary"):
        if not text.strip():
            st.warning("Enter a transcript segment first.")
        else:
            with st.spinner("Loading LaBSE. Its model weights download on the first run..."):
                torch, config, checkpoint, tokenizer, encoder, classifier = load_classifier()
            tokens = tokenizer(
                text.strip(),
                return_tensors="pt",
                truncation=True,
                max_length=config["max_length"],
            )
            with torch.inference_mode():
                hidden = encoder(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                embedding = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                standardized = (embedding - checkpoint["scaler_mean"]) / checkpoint["scaler_scale"]
                probabilities = torch.softmax(classifier(standardized), dim=1)[0]

            labels = config["id2label"]
            ranked = sorted(
                ((labels[str(i)], float(prob)) for i, prob in enumerate(probabilities)),
                key=lambda item: item[1],
                reverse=True,
            )
            st.subheader(f"Prediction: {ranked[0][0].title()}")
            st.caption("Model confidence scores are estimates, not calibrated probabilities.")
            st.bar_chart(
                {label.title(): probability for label, probability in ranked},
                horizontal=True,
            )

metric = app_config.get("best_val_test_macro_f1")
if metric is not None:
    st.caption(
        f"Notebook-recorded macro-F1: {metric:.3f}. "
        "Treat predictions cautiously; performance varies by class and transcript."
    )

st.divider()
st.markdown("Made with ❤️ by [Numan Asghar](https://portfolio-numanasghar.vercel.app/)")
