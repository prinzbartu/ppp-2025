
# app.py
import os
import json
import re
import logging
from html import unescape
from pathlib import Path

from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

# -----------------------------
# Setup & Logging
# -----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("phishnchips")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Model" / "phishing_email_model.joblib"
META_PATH  = BASE_DIR / "Model" / "preprocessor_columns.json"

# -----------------------------
# Cleaning (mirror training)
# -----------------------------
URL_REGEX = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
TAG_REGEX = re.compile(r"&lt;[^&gt;]+&gt;")  # mirrors training-time HTML-escaped tag removal
WS_REGEX  = re.compile(r"\s+")

def clean_text(s: str, *, remove_urls: bool = False) -> str:
    s = unescape(str(s))
    if remove_urls:
        s = URL_REGEX.sub(" URL ", s)
    s = TAG_REGEX.sub(" ", s)   # strip HTML-escaped tags
    s = s.lower()
    s = WS_REGEX.sub(" ", s).strip()
    return s

# -----------------------------
# Model & metadata loader
# -----------------------------
def load_assets():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    pipe = joblib.load(MODEL_PATH)

    text_feature_name = "text"
    remove_urls = False
    try:
        with open(META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        text_feature_name = meta.get("text_feature_name", "text")
        remove_urls = meta.get("remove_urls", False)
    except FileNotFoundError:
        logger.warning("Metadata file not found; using defaults.")

    return pipe, text_feature_name, remove_urls

# Load once at startup
PIPE, TEXT_FEATURE_NAME, REMOVE_URLS = load_assets()

# -----------------------------
# Flask app
# -----------------------------
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"),
            static_folder=str(BASE_DIR / "static"))

MIN_TEXT_CHARS = 10  # mirror your training threshold

def predict_subject_body(subject: str, body: str):
    combined_text = f"{subject.strip()} {body.strip()}".strip()
    text_clean = clean_text(combined_text, remove_urls=REMOVE_URLS)
    if len(text_clean) < MIN_TEXT_CHARS:
        return None, None, "[ERROR] Text too short after cleaning."

    X = pd.DataFrame({TEXT_FEATURE_NAME: [text_clean]})

    pred = int(PIPE.predict(X)[0])
    prob = None
    try:
        prob = float(PIPE.predict_proba(X)[0, 1])
    except Exception:
        prob = None

    label_str = "phishing" if pred == 1 else "legitimate"
    return pred, prob, label_str

# Optional landing page to host your form
@app.get("/")
def index():
    return render_template("index.html")

# JSON API endpoint to handle form submissions
@app.post("/predict")
def predict():
    try:
        content_type = request.headers.get("Content-Type", "")
        if "application/json" in content_type:
            data = request.get_json(silent=True) or {}
            subject = (data.get("subject") or "").strip()
            body = (data.get("body") or "").strip()
        else:
            # form-encoded (e.g., application/x-www-form-urlencoded or multipart/form-data)
            subject = (request.form.get("subject") or "").strip()
            body = (request.form.get("body") or "").strip()

        if not subject and not body:
            return jsonify({"error": "Subject and/or Body required."}), 400

        pred, prob, label_or_error = predict_subject_body(subject, body)

        if pred is None:
            return jsonify({"error": label_or_error}), 400

        return jsonify({
            "prediction": int(pred),
            "label": label_or_error,         # "phishing" or "legitimate"
            "probability": prob              # may be None if the classifier lacks predict_proba
        }), 200

    except Exception as e:
        logger.exception("Prediction error")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # For local dev only; use gunicorn/waitress in production
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
