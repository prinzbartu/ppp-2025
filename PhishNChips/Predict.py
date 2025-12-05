import argparse
import sys
import json
import re
from html import unescape
from pathlib import Path

import joblib
import pandas as pd

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Model" / "phishing_email_model.joblib"
META_PATH  = BASE_DIR / "Model" / "preprocessor_columns.json"

# -----------------------------
# Cleaning (mirror training)
# -----------------------------
URL_REGEX = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
# Use real <tag> regex (not HTML-escaped)
TAG_REGEX = re.compile(r"<[^>]+>")
WS_REGEX  = re.compile(r"\s+")

def clean_text(s: str, *, remove_urls: bool = False) -> str:
    s = unescape(str(s))
    if remove_urls:
        s = URL_REGEX.sub(" URL ", s)
    s = TAG_REGEX.sub(" ", s)   # strip HTML tags
    s = s.lower()
    s = WS_REGEX.sub(" ", s).strip()
    return s

# -----------------------------
# Load model + metadata
# -----------------------------
def load_assets():
    if not MODEL_PATH.exists():
        sys.exit(f"[ERROR] Model not found: {MODEL_PATH}")
    try:
        pipe = joblib.load(MODEL_PATH)
    except Exception as e:
        sys.exit(f"[ERROR] Failed to load model: {e}")

    # Metadata: optional but helpful (e.g., remove_urls flag, text feature name)
    text_feature_name = "text"
    remove_urls = False
    try:
        with open(META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        text_feature_name = meta.get("text_feature_name", "text")
        remove_urls = meta.get("remove_urls", False)
    except FileNotFoundError:
        pass

    return pipe, text_feature_name, remove_urls

# -----------------------------
# Predict using subject + body
# -----------------------------
def predict_subject_body(pipe, subject: str, body: str, text_feature_name: str, remove_urls: bool):
    combined_text = f"{subject.strip()} {body.strip()}".strip()
    text_clean = clean_text(combined_text, remove_urls=remove_urls)

    # Pipeline expects a DataFrame with a single 'text' column
    X = pd.DataFrame({text_feature_name: [text_clean]})

    pred = pipe.predict(X)[0]
    prob = None
    try:
        prob = float(pipe.predict_proba(X)[0, 1])
    except Exception:
        prob = None
    return int(pred), prob

# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Predict phishing vs legitimate from SUBJECT + BODY inputs."
    )
    parser.add_argument("--subject", type=str, default=None, help="Email subject")
    parser.add_argument("--body", type=str, default=None, help="Email body (multi-line allowed)")
    args = parser.parse_args()

    pipe, text_feature_name, remove_urls = load_assets()

    # If flags not provided, prompt interactively
    if args.subject is None:
        subject = input("Subject: ").strip()
    else:
        subject = args.subject.strip()

    if args.body is None:
        print("Body (finish with Ctrl+D on Linux/Mac or Ctrl+Z+Enter on Windows):")
        try:
            body = sys.stdin.read().strip()
        except KeyboardInterrupt:
            sys.exit("\n[INFO] Cancelled.")
        if not body:
            sys.exit("[ERROR] No body provided.")
    else:
        body = args.body.strip()

    pred, prob = predict_subject_body(
        pipe=pipe,
        subject=subject,
        body=body,
        text_feature_name=text_feature_name,
        remove_urls=remove_urls
    )

    label_str = "phishing" if pred == 1 else "legitimate"
    if prob is not None:
        print(f"Prediction: {label_str} (class={pred}, probability={prob:.4f})")
    else:
        print(f"Prediction: {label_str} (class={pred}, probability: not available)")

if __name__ == "__main__":
    main()
