"""
PhishGuard URL ML Scorer — Inference module.

Loads the trained URL phishing detection model and provides a scoring
function for use by the URL agent.

The scorer:
- Loads the saved pipeline (preprocessor + classifier) on first call.
- Extracts features from the URL using the same logic as training.
- Returns a phishing probability (0.0–1.0) and the top contributing features.
- Fails gracefully if the model file is missing or corrupted.
- Never visits or opens the submitted URL.
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import numpy as np

# Lazy-loaded globals
_model_pipeline = None
_model_metadata = None
_model_load_error: Optional[str] = None
_feature_importance: Optional[Dict] = None

MODEL_DIR = Path(__file__).resolve().parent / "models"
REPORT_DIR = Path(__file__).resolve().parent / "reports"
MODEL_PATH = MODEL_DIR / "url_phishing_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
IMPORTANCE_PATH = REPORT_DIR / "feature_importance.json"


def _load_model():
    """Lazy-load the model pipeline and metadata. Called once."""
    global _model_pipeline, _model_metadata, _model_load_error, _feature_importance

    if _model_pipeline is not None or _model_load_error is not None:
        return  # Already loaded or already failed

    try:
        if not MODEL_PATH.exists():
            _model_load_error = f"Model file not found: {MODEL_PATH}"
            print(f"PhishGuard ML: {_model_load_error}")
            return

        import joblib
        _model_pipeline = joblib.load(MODEL_PATH)

        # Load metadata
        if METADATA_PATH.exists():
            with open(METADATA_PATH) as f:
                _model_metadata = json.load(f)

        # Load feature importance for explanations
        if IMPORTANCE_PATH.exists():
            with open(IMPORTANCE_PATH) as f:
                _feature_importance = json.load(f)

        print("PhishGuard ML: URL phishing model loaded successfully.")

    except Exception as exc:
        _model_load_error = f"Failed to load model: {type(exc).__name__}: {exc}"
        print(f"PhishGuard ML: {_model_load_error}")


def score_url(url: str) -> Dict[str, Any]:
    """
    Score a URL for phishing risk using the trained ML model.

    Parameters
    ----------
    url : str
        The URL to analyse.

    Returns
    -------
    dict with keys:
        - "available": bool — whether the ML model is loaded.
        - "phishing_probability": float or None — P(phishing), 0.0 to 1.0.
        - "prediction": str or None — "phishing" or "legitimate".
        - "confidence": float or None — model confidence in its prediction.
        - "top_features": list of str — features most influential globally.
        - "error": str or None — error message if scoring failed.

    Notes
    -----
    The phishing_probability is the model's output for the phishing class.
    It is NOT a calibrated probability — treat it as a risk indicator.
    """
    _load_model()

    if _model_load_error or _model_pipeline is None:
        return {
            "available": False,
            "phishing_probability": None,
            "prediction": None,
            "confidence": None,
            "top_features": [],
            "error": _model_load_error or "Model not loaded.",
        }

    try:
        from ml.url_features import features_to_dataframe

        df = features_to_dataframe(url)

        # Predict class and probability
        pred_class = _model_pipeline.predict(df)[0]
        pred_proba = _model_pipeline.predict_proba(df)[0]

        # pred_proba[0] = P(class 0 = phishing), pred_proba[1] = P(class 1 = legitimate)
        phishing_prob = float(pred_proba[0])
        legit_prob = float(pred_proba[1])

        prediction = "phishing" if pred_class == 0 else "legitimate"
        confidence = float(max(pred_proba))

        # Get top contributing features (globally, from importance report)
        top_features = _get_top_features()

        return {
            "available": True,
            "phishing_probability": round(phishing_prob, 4),
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "top_features": top_features,
            "error": None,
        }

    except Exception as exc:
        return {
            "available": False,
            "phishing_probability": None,
            "prediction": None,
            "confidence": None,
            "top_features": [],
            "error": f"Scoring error: {type(exc).__name__}: {exc}",
        }


def _get_top_features(n: int = 5) -> List[str]:
    """Return the top N globally important features from the importance report."""
    if _feature_importance is None:
        return []

    try:
        # Find the best model's importance data
        for model_name in _feature_importance:
            perm = _feature_importance[model_name].get("permutation_importance", {})
            if perm:
                sorted_feats = sorted(perm.items(), key=lambda x: x[1]["mean"], reverse=True)
                return [f[0] for f in sorted_feats[:n]]
    except Exception:
        pass

    return []


def is_model_available() -> bool:
    """Check if the ML model can be loaded without actually scoring."""
    _load_model()
    return _model_pipeline is not None
