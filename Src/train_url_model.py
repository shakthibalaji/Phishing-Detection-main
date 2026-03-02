# Src/train_url_model.py
from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR=Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

# IMPORTANT: custom transformer must be imported from an importable module
from api.url_features import normalize_url, URLStatsTransformer


# ----------------------------
# PATHS
# ----------------------------
BASE_DIR = Path(__file__).resolve().parents[1]   # project root
DATASET_PATH = BASE_DIR / "Data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "phishguard_model.joblib"
META_PATH = MODEL_DIR / "train_meta.json"

PHISHING_LABEL = 0
LEGIT_LABEL = 1


def find_columns(df: pd.DataFrame):
    cols = {c.lower(): c for c in df.columns}
    url_col = cols.get("url") or cols.get("urls") or cols.get("link") or cols.get("website")
    label_col = cols.get("label") or cols.get("class") or cols.get("target") or cols.get("result")
    if url_col is None or label_col is None:
        raise ValueError(f"Could not detect URL/label columns. Found: {list(df.columns)}")
    return url_col, label_col


def coerce_labels(y_raw: pd.Series) -> np.ndarray:
    """
    Ensure mapping: 0=phishing, 1=legitimate
    Works with numeric labels or string labels.
    """
    if pd.api.types.is_numeric_dtype(y_raw):
        y = y_raw.astype(int).to_numpy()
        uniq = set(np.unique(y))
        if uniq == {0, 1}:
            return y
        # If dataset uses other numeric labels, map min->0 max->1
        vals = sorted(list(uniq))
        mapping = {vals[0]: PHISHING_LABEL, vals[-1]: LEGIT_LABEL}
        return np.array([mapping[v] for v in y], dtype=int)

    s = y_raw.astype(str).str.lower()
    phishing_keys = ["phish", "malicious", "spam", "bad", "fraud"]
    legit_keys = ["legit", "benign", "good", "safe"]

    y = []
    for v in s:
        if any(k in v for k in phishing_keys):
            y.append(PHISHING_LABEL)
        elif any(k in v for k in legit_keys):
            y.append(LEGIT_LABEL)
        else:
            # fallback (conservative)
            y.append(PHISHING_LABEL)
    return np.array(y, dtype=int)


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_PATH)
    url_col, label_col = find_columns(df)

    # Clean & normalize URLs
    df = df[[url_col, label_col]].dropna()
    df[url_col] = df[url_col].astype(str)
    urls = [normalize_url(u) for u in df[url_col].tolist()]

    # Labels
    y = coerce_labels(df[label_col])
    X = np.array(urls, dtype=object)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # ----------------------------
    # Feature extraction
    # ----------------------------
    tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=250000
    )

    features = FeatureUnion(
        transformer_list=[
            ("tfidf", Pipeline([("tfidf", tfidf)])),
            ("stats", URLStatsTransformer()),
        ],  
        n_jobs=1# stable on Windows
    )

    clf = LogisticRegression(
        max_iter=2500,
        class_weight="balanced",
    )

    model = Pipeline([
        ("features", features),
        ("clf", clf),
    ])

    print("[INFO] Training...")
    model.fit(X_train, y_train)

    print("[INFO] Evaluating...")
    probs = model.predict_proba(X_test)
    preds = model.predict(X_test)

    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    print("Confusion matrix [rows true 0/1, cols pred 0/1]:\n", cm)
    print("\nReport:\n", classification_report(y_test, preds, digits=4))

    auc = roc_auc_score(y_test, probs[:, 1])
    print("\nROC-AUC (class 1 = legitimate):", float(auc))

    joblib.dump(model, MODEL_PATH)
    print(f"\n✅ Saved model: {MODEL_PATH}")

    meta = {
        "dataset": str(DATASET_PATH),
        "url_col": url_col,
        "label_col": label_col,
        "label_meaning": {"0": "phishing", "1": "legitimate"},
        "confusion_matrix": cm.tolist(),
        "roc_auc_legit": float(auc),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"✅ Saved meta:  {META_PATH}")


if __name__ == "__main__":
    main()