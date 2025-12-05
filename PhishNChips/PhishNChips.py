# Phish 'n Chips Training Model
# Recognize Phishing Emails
# By Damanjit Singh (Website Developer) & Kaan B. Türkmen (Model Developer & Trainer)
import re
import os
import json
import warnings
from html import unescape

import pandas as pd

# sklearn Libraries that are needed for this project
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score
)
from sklearn.feature_selection import SelectKBest, chi2
import joblib

# Configs
RANDOM_STATE    = 40 # Seed for the Model (Random, to make results reproducible)
TEST_SIZE       = 0.1 # Test Data size as Percentage, other part is Training Data
MAX_FEATURES    = 20_000 # Maximum Capacity of Features to save by the Model
NGRAMS          = (1, 2) # Use unigrams and bigrams, so single words and 2-word combinations while Training
CLASS_WEIGHT    = "balanced" # Handle imbalance between phishing and legitimate
MIN_TEXT_CHARS  = 10 # Drops texts that are shorter than 20 characters, since they are no use for Training
REMOVE_URLS     = True # Whether URLs should just be like normal words or not
STOP_WORDS      = "english" # Remove common English stopwords that dont affect the Emails label ("the", "and", "is", ...)
SAVE_DIRNAME    = "Model" # Directory where the Model is saved
CHUNK_SIZE      = 1000 # Print the progress every 1000 checks
USE_GRID_SEARCH = True # Since its set to True, it will do Hyperparameter Tuning
SAMPLE_FRAC     = 0.0 # Use all of the samples for training (using 0.1 for example would make it drop 90% of the data set)

# Gets rid of annoying warnings that dont really affect the Training, which are caused by Libraries like sklearn or pandas
warnings.filterwarnings("ignore", category=UserWarning)

# Prepare the Pipeline that prints each batch of 1000 Checkups
def pipeline_batch_prints(X_test_df: pd.DataFrame, y_test: pd.Series, pipeline: Pipeline, chunk_size: int = CHUNK_SIZE):
    y_test = y_test.astype(int)
    total = len(X_test_df)

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        X_chunk = X_test_df.iloc[start:end]

        preds = pipeline.predict(X_chunk)

        pred_phish = int((preds == 1).sum())
        pred_legit = int((preds == 0).sum())

        y_chunk = y_test.iloc[start:end].to_numpy()
        true_phish = int((y_chunk == 1).sum())
        true_legit = int((y_chunk == 0).sum())

        print(
            f"Emails {start}-{end-1} checked. "
            f"Determined {pred_phish} as phishing and {pred_legit} as legitimate, "
            f"when {true_phish} were actually phishing and {true_legit} were legitimate.",
            flush=True
        )

# Paths
DATA_PATH = r"PhishNChips\combined_phishing_emails.csv"
OUT_DIR   = r"PhishNChips\Model"

print(f"[STATUS] Loading dataset from: {DATA_PATH}", flush=True)

# Loads the Dataset using Pandas
df = pd.read_csv(DATA_PATH, low_memory=False)

# Shows the shape of the data -> Amount of rows and columns
print(f"[INFO] Raw shape: {df.shape}", flush=True)
print(f"[INFO] Columns: {list(df.columns)}", flush=True)

# Find the Subject and Body of the email. Problem is, that each .csv file in the Dataset has a different structure
candidate_body_cols    = ["body", "Email_Content", "message", "Email Body", "Email_Body"]
candidate_subject_cols = ["subject", "Email_Subject", "Email Subject"]

# Try to find data with those column and subject candidates
def pick_first_existing(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None

body_col    = pick_first_existing(df.columns, candidate_body_cols)
subject_col = pick_first_existing(df.columns, candidate_subject_cols)

# Put the subject and body together as one continuous string
subject_series = df[subject_col].astype(str) if subject_col else ""
body_series    = df[body_col].astype(str) if body_col else ""

# Then, combine both subject and body for the Model
if isinstance(subject_series, str) and isinstance(body_series, str):
    df["__text"] = (subject_series + " " + body_series).strip()
else:
    df["__text"] = (
        (subject_series if not isinstance(subject_series, str) else df[subject_col].astype(str).fillna(""))
        + " " +
        (body_series    if not isinstance(body_series, str)    else df[body_col].astype(str).fillna(""))
    ).str.strip()

# Clean up the text and make it more simple, only give the main parts to the Model
URL_REGEX = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE) # Find URLs and in this case replace them with a placeholder
TAG_REGEX = re.compile(r"<[^>]+>") # Find HTML Tags and replace them with the actual HTML
WS_REGEX  = re.compile(r"\s+") # Find whitespaces and just delete them into one

# Cleanup Function
def clean_text(s: str, *, remove_urls: bool = REMOVE_URLS) -> str:
    s = unescape(str(s))
    if remove_urls:
        s = URL_REGEX.sub(" URL ", s)     
    s = TAG_REGEX.sub(" ", s)             
    s = s.lower()
    s = WS_REGEX.sub(" ", s).strip()
    return s

print("[STATUS] Cleaning text…", flush=True)
df["__text"] = df["__text"].apply(lambda t: clean_text(t, remove_urls=REMOVE_URLS)) # Cleans every single text column in the Dataset
df = df[df["__text"].str.len() >= MIN_TEXT_CHARS].drop_duplicates(subset=["__text"]) # Removes the very short texts as defined at the start
print(f"[INFO] After text cleaning: {df.shape}", flush=True)

# Normalize the labels and map them with integers (if not already)
LABEL_MAP_STR = {"phishing": 1, "legitimate": 0}

def normalize_label(x):
    try:
        xi = int(str(x).strip())
        if xi in (0, 1):
            return xi
    except Exception:
        pass
    xs = str(x).strip().lower()
    return LABEL_MAP_STR.get(xs, None)

# Find the rows in the Datasets that have missing values and drop them to avoid confusion while Training
df["__label"] = df["label"].apply(normalize_label)
pre_drop = len(df)
df = df.dropna(subset=["__label", "__text"]).copy()
df["__label"] = df["__label"].astype(int)
print(f"[INFO] Dropped {pre_drop - len(df)} rows due to invalid/missing labels/text", flush=True)
print(f"[INFO] Class distribution: {df['__label'].value_counts().to_dict()}", flush=True)

# This is for the Sameple Frac as configured above, if you only want a part of the Dataset
if 0.0 < SAMPLE_FRAC < 1.0:
    df = df.sample(frac=SAMPLE_FRAC, random_state=RANDOM_STATE)
    print(f"[INFO] Sampled dataset to: {df.shape}", flush=True)

# Train-Test-Split time!
X_text = df["__text"]
y = df["__label"]

# Prepare the features for the pipeline, it needs a text
features_df = pd.DataFrame({"text": X_text})

X_train, X_test, y_train, y_test = train_test_split(
    features_df, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"[INFO] Train size: {X_train.shape}, Test size: {X_test.shape}", flush=True)

# For the text-only pipeline
text_transformer = TfidfVectorizer(
    stop_words=STOP_WORDS,          # "english"
    max_features=20_000,            # lower dimensionality
    ngram_range=(1, 2),             # keep uni + bigrams
    min_df=3,                       # drop tokens seen in <3 docs
    max_df=0.90,                    # drop tokens in >90% docs
    sublinear_tf=True,              # log-scale term frequency
    strip_accents="unicode",
    norm="l2"
)



# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[("text", text_transformer, "text")],
    remainder="drop",
)

# Build pipeline: TF-IDF -> SelectKBest -> LogisticRegression
pipe = Pipeline(steps=[
    ("prep", preprocessor),                      # your ColumnTransformer with "text"
    ("sel",  SelectKBest(chi2, k=15000)),        # keep only top 15k informative features
    ("clf",  LogisticRegression(
        max_iter=2000,
        class_weight=CLASS_WEIGHT,
        solver="liblinear",
        C=0.5                                    # stronger L2 regularization
    ))
])

# Model (In this case its LogisticRegression)
clf = LogisticRegression(
    max_iter=2000,
    class_weight=CLASS_WEIGHT,
    solver="liblinear",
)

# Put them all together into the pipeline
pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])

# Grid-Search and Hyperparameter Tuning
if USE_GRID_SEARCH:
    print("[STATUS] Starting GridSearchCV…", flush=True)
    param_grid = {
        "prep__text__max_features": [10_000, 20_000],
        "prep__text__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.5, 1.0, 2.0],
        "clf__penalty": ["l2"]
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    grid = GridSearchCV(
        pipe, param_grid=param_grid, scoring="f1",
        cv=cv, n_jobs=-1, verbose=3
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    print(f"[INFO] Best params: {grid.best_params_}", flush=True)
else:
    print("[STATUS] Fitting baseline model (no grid search)…", flush=True)
    best_model = pipe.fit(X_train, y_train)

# -----------------------------
# 9) Batch progress printing on test set
# -----------------------------
print("[INFO] Running batch progress evaluation…", flush=True)
pipeline_batch_prints(
    X_test_df=X_test,
    y_test=y_test,
    pipeline=best_model,
    chunk_size=CHUNK_SIZE
)

# -----------------------------
# 10) Final evaluation
# -----------------------------
print("\n[INFO] Computing overall metrics…", flush=True)
y_pred = best_model.predict(X_test)

print(f"[RESULT] Accuracy: {accuracy_score(y_test, y_pred):.4f}", flush=True)
print("[RESULT] Classification Report:\n", classification_report(y_test, y_pred, digits=4), flush=True)
print("[RESULT] Confusion Matrix:\n", confusion_matrix(y_test, y_pred), flush=True)

# ROC-AUC if supported
try:
    if hasattr(best_model.named_steps["clf"], "predict_proba"):
        y_prob = best_model.predict_proba(X_test)[:, 1]
        print(f"[RESULT] ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}", flush=True)
except Exception as e:
    print(f"[WARN] ROC-AUC skipped: {e}", flush=True)

# Save the Model 

# -----------------------------
# 11) Save artifacts
# -----------------------------
# Build file paths with os.path.join, not OUT_DIR / "..."
MODEL_PATH = os.path.join(OUT_DIR, "phishing_email_model.joblib")
META_PATH  = os.path.join(OUT_DIR, "preprocessor_columns.json")

joblib.dump(best_model, MODEL_PATH)

meta = {
    "text_feature_name": "text",
    "numeric_features": [],
    "tfidf_params": {
        "stop_words": STOP_WORDS,
        "strip_accents": "unicode",
        "max_features": MAX_FEATURES,
        "ngram_range": NGRAMS
    },
    "chunk_size": CHUNK_SIZE,
    "use_grid_search": USE_GRID_SEARCH,
    "sample_frac": SAMPLE_FRAC,
    "remove_urls": REMOVE_URLS
}
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"\n[SAVED] Model: {MODEL_PATH}", flush=True)
print(f"[SAVED] Preprocessor metadata: {META_PATH}", flush=True)
