from __future__ import annotations

import os
import re
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Import your feature code (must exist at Phishing_Guide/api/url_features.py)
# If your transformer/class names are different, keep this import but adjust the names you use in training.
from api.url_features import normalize_url

# ----------------------------
# LABELS (as you confirmed)
# ----------------------------
PHISHING_LABEL = 0
LEGIT_LABEL = 1

# ----------------------------
# PATHS
# ----------------------------
BASE_DIR = Path(__file__).resolve().parents[1]  # project root = Phishing_Guide
MODEL_DIR = BASE_DIR / "model"
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "phishguard_model.joblib")
MODEL_PATH = MODEL_DIR / MODEL_FILENAME


# ----------------------------
# API APP
# ----------------------------
app = FastAPI(title="PhishGuard API", version="1.0.0")

# Allow frontend (Vite) to call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------
# SCHEMAS
# ----------------------------
class PredictRequest(BaseModel):
    url: str = Field(..., min_length=3, description="URL to analyze")


class ExplanationItem(BaseModel):
    title: str
    message: str
    severity: str = Field(..., pattern="^(low|medium|high)$")


class PredictResponse(BaseModel):
    normalized_url: str
    is_phishing: bool
    phishing_prob: float
    legit_prob: float
    confidence: float
    label: str
    explanation: List[ExplanationItem]
    model_signals: List[Dict[str, Any]]


# ----------------------------
# MODEL LOADING
# ----------------------------
_MODEL = None
_MODEL_ERROR: Optional[str] = None


def load_model():
    global _MODEL, _MODEL_ERROR
    _MODEL_ERROR = None
    _MODEL = None

    if not MODEL_PATH.exists():
        _MODEL_ERROR = f"Model file not found at: {MODEL_PATH}"
        return None

    try:
        _MODEL = joblib.load(MODEL_PATH)
        return _MODEL
    except Exception as e:
        _MODEL_ERROR = f"Failed to load model: {e}"
        _MODEL = None
        return None


def get_model():
    global _MODEL
    if _MODEL is None:
        load_model()
    return _MODEL


# ----------------------------
# HELPERS
# ----------------------------
def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def compute_probs(model, url: str) -> Dict[str, float]:
    """
    Returns:
      phishing_prob = P(class=0)
      legit_prob    = P(class=1)
    Uses model.classes_ so it never flips by accident.
    """
    X = [url]
    proba = model.predict_proba(X)[0]
    classes = list(getattr(model, "classes_", []))

    if not classes:
        # fallback (rare)
        phishing_prob = float(proba[0])
        legit_prob = float(proba[1]) if len(proba) > 1 else 1.0 - phishing_prob
        return {"phishing_prob": clamp01(phishing_prob), "legit_prob": clamp01(legit_prob)}

    # Your confirmed mapping: phishing=0 legit=1
    if PHISHING_LABEL in classes:
        phishing_prob = float(proba[classes.index(PHISHING_LABEL)])
    else:
        phishing_prob = float(proba[0])

    if LEGIT_LABEL in classes:
        legit_prob = float(proba[classes.index(LEGIT_LABEL)])
    else:
        legit_prob = 1.0 - phishing_prob

    return {"phishing_prob": clamp01(phishing_prob), "legit_prob": clamp01(legit_prob)}


def human_explanation(normalized: str) -> List[ExplanationItem]:
    """
    Pure human-friendly heuristics (not model weights).
    This is for hackathon explainability to non-IT people.
    """
    items: List[ExplanationItem] = []

    # Basic checks
    has_https = normalized.startswith("https://")
    if not has_https:
        items.append(
            ExplanationItem(
                title="Not using HTTPS",
                message="This link does not use HTTPS. HTTPS encrypts data, so non-HTTPS links can be risky (especially for logins).",
                severity="medium",
            )
        )

    # Lots of dots can indicate subdomain tricks
    dot_count = normalized.count(".")
    if dot_count >= 4:
        items.append(
            ExplanationItem(
                title="Many dots in the address",
                message="This link has many dots. Attackers often use extra subdomains to make a fake link look like a real brand.",
                severity="medium",
            )
        )

    # @ in URL is suspicious
    if "@" in normalized:
        items.append(
            ExplanationItem(
                title="Contains '@' symbol",
                message="The '@' symbol in a link can hide the real destination. This is a common trick in phishing.",
                severity="high",
            )
        )

    # IP address as host
    if re.search(r"https?://\d{1,3}(\.\d{1,3}){3}", normalized):
        items.append(
            ExplanationItem(
                title="Uses a raw IP address",
                message="Real companies usually use a domain name. Links using a direct IP address are often suspicious.",
                severity="high",
            )
        )

    # very long URLs
    if len(normalized) >= 90:
        items.append(
            ExplanationItem(
                title="Very long link",
                message="This link is unusually long. Phishing links are often long to hide the important part of the domain.",
                severity="medium",
            )
        )

    # If no heuristic triggered
    if not items:
        items.append(
            ExplanationItem(
                title="No obvious red flags",
                message="This link doesn't show common phishing patterns like strange symbols or excessive subdomains. Still verify the domain before logging in.",
                severity="low",
            )
        )

    return items


def model_signals_from_pipeline(model) -> List[Dict[str, Any]]:
    """
    Optional: extract top feature contributions if this is a linear model with named features.
    If unavailable, return empty list (UI should handle it).
    """
    signals: List[Dict[str, Any]] = []

    try:
        # Pipeline expected: model.named_steps["features"], model.named_steps["clf"]
        if hasattr(model, "named_steps") and "clf" in model.named_steps:
            clf = model.named_steps["clf"]
        else:
            clf = model

        # Only works for linear models with coef_
        if not hasattr(clf, "coef_"):
            return []

        # Try to get feature names
        feature_names = None
        if hasattr(model, "named_steps") and "features" in model.named_steps:
            feats = model.named_steps["features"]
            if hasattr(feats, "get_feature_names_out"):
                feature_names = list(feats.get_feature_names_out())

        # If we can't name features, skip signals
        if not feature_names:
            return []

        # coef_ shape: (n_classes, n_features) or (1, n_features)
        coef = clf.coef_
        if coef.ndim == 2 and coef.shape[0] >= 1:
            # We want phishing class (0). Many sklearn linear models give coef for class 1 in binary;
            # so safest is: compute per-class via decision_function? Hard.
            # We'll output absolute strongest weights as "signals" (still useful).
            weights = coef[0]
        else:
            weights = coef.ravel()

        # Top weights by absolute magnitude
        idx = np.argsort(np.abs(weights))[::-1][:12]
        for i in idx:
            signals.append(
                {
                    "feature": str(feature_names[i]),
                    "weight": float(weights[i]),
                    "direction": "higher-risk" if weights[i] > 0 else "lower-risk",
                }
            )

        return signals
    except Exception:
        return []


# ----------------------------
# ROUTES
# ----------------------------
@app.get("/health")
def health():
    model = get_model()
    return {
        "status": "ok",
        "project_root": str(BASE_DIR),
        "model_path": str(MODEL_PATH),
        "model_exists": MODEL_PATH.exists(),
        "model_loaded": model is not None,
        "model_error": _MODEL_ERROR,
        "label_map": {"phishing": PHISHING_LABEL, "legit": LEGIT_LABEL},
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = get_model()
    if model is None:
        raise HTTPException(status_code=500, detail=_MODEL_ERROR or "Model not loaded")

    try:
        normalized = normalize_url(req.url)
        probs = compute_probs(model, normalized)

        phishing_prob = probs["phishing_prob"]
        legit_prob = probs["legit_prob"]

        # Decision
        is_phishing = phishing_prob >= 0.5
        label = "PHISHING" if is_phishing else "LEGITIMATE"

        # Confidence: distance from 0.5
        confidence = clamp01(abs(phishing_prob - 0.5) * 2.0)

        return PredictResponse(
            normalized_url=normalized,
            is_phishing=is_phishing,
            phishing_prob=phishing_prob,
            legit_prob=legit_prob,
            confidence=confidence,
            label=label,
            explanation=human_explanation(normalized),
            model_signals=model_signals_from_pipeline(model),
        )

    except HTTPException:
        raise
    except Exception as e:
        tb = traceback.format_exc()
        raise HTTPException(status_code=500, detail=f"{e}\n{tb}")