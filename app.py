import json
import os
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "phase2_cache" / "streamlit_weights"
CHECKPOINT_PATH = WEIGHTS_DIR / "emotion_classifier.pt"
CONFIG_PATH = WEIGHTS_DIR / "model_config.json"

st.set_page_config(page_title="Podcast Emotion Classifier")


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


if not CONFIG_PATH.is_file():
    st.error(f"Model config not found: {CONFIG_PATH}")
    st.stop()

app_config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
st.title("Podcast Emotion Classifier")
st.write(
    "Enter a transcript segment to estimate its emotion using the project's "
    "trained 12-class model."
)
st.caption("The first classification may take a while while the LaBSE encoder downloads.")

text = st.text_area("Transcript segment", height=160, placeholder="Type or paste a segment...")

if st.button("Classify emotion", type="primary"):
    if not text.strip():
        st.warning("Enter a transcript segment first.")
    else:
        with st.spinner(
            "Loading LaBSE. Its model weights download on the first run..."
        ):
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
