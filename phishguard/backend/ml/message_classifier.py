"""
PhishGuard Message, SMS & Email Phishing Classifier.

Combines:
1. Trained TF-IDF + linear/probabilistic ML classifier (loaded from
   ml/models/message_phishing_model.joblib).
2. Cybersecurity indicator & scam-category extraction covering:
   - OTP theft attempts
   - Fake bank / KYC update alerts
   - Payment / UPI scams
   - Account suspension / lock threats
   - Credential theft
   - Prize / reward / refund scams
   - Brand impersonation & urgency

Fails gracefully if the model file is missing or corrupted.
Never executes any links or code contained in submitted text.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

MODEL_DIR = Path(__file__).resolve().parent / "models"
REPORT_DIR = Path(__file__).resolve().parent / "reports"
MODEL_PATH = MODEL_DIR / "message_phishing_model.joblib"
METADATA_PATH = MODEL_DIR / "message_model_metadata.json"

_message_pipeline = None
_message_metadata: Optional[Dict[str, Any]] = None
_message_load_error: Optional[str] = None

# Scam category patterns (matched case-insensitively on untrusted text)
SCAM_PATTERNS: Dict[str, List[str]] = {
    "otp_theft": [
        r"\botp\b",
        r"\bone[- ]time[- ]password\b",
        r"\bverification code\b",
        r"\bpasscode\b",
        r"\b2fa\b",
        r"\bshare (?:the |your )?code\b",
        r"\bpin\b",
    ],
    "bank_kyc_scam": [
        r"\bkyc\b",
        r"\bknow your customer\b",
        r"\bpan\s*(?:card|update|verify)\b",
        r"\baadhaar\b",
        r"\bbank account\b",
        r"\bsbi\b",
        r"\bhdfc\b",
        r"\bicici\b",
        r"\baxis bank\b",
        r"\brbi\b",
    ],
    "payment_upi_scam": [
        r"\bupi\b",
        r"\bpaytm\b",
        r"\bgpay\b",
        r"\bphonepe\b",
        r"\bcollect request\b",
        r"\bscan (?:the )?qr\b",
        r"\bpayment (?:failed|pending|declined)\b",
        r"\brefund\b",
        r"\bprocessing fee\b",
        r"\bwire transfer\b",
    ],
    "account_suspension": [
        r"\bsuspended\b",
        r"\blocked\b",
        r"\bdeactivated\b",
        r"\baccount will be closed\b",
        r"\brestricted\b",
        r"\bunusual activity\b",
        r"\bunauthorized (?:login|access|transaction)\b",
    ],
    "credential_theft": [
        r"\bconfirm your password\b",
        r"\breset your password\b",
        r"\bverify your account\b",
        r"\bupdate your (?:account|details|credentials)\b",
        r"\blogin (?:here|now|immediately)\b",
        r"\bpassword\b",
    ],
    "prize_reward_scam": [
        r"\bclaim your\b",
        r"\bprize\b",
        r"\bwon\b",
        r"\blottery\b",
        r"\bcashback\b",
        r"\bgift card\b",
        r"\bcongratulations\b",
        r"\breward\b",
    ],
}

URGENCY_PHRASES: List[str] = [
    "urgent",
    "immediately",
    "act now",
    "within 24",
    "within 12",
    "expires today",
    "final warning",
    "last chance",
    "verify now",
    "click here",
    "asap",
    "suspended",
    "account will be closed",
    "legal action",
]

CATEGORY_LABELS: Dict[str, str] = {
    "otp_theft": "OTP / Verification Code Theft",
    "bank_kyc_scam": "Fake Bank / KYC Alert",
    "payment_upi_scam": "Payment / UPI Scam",
    "account_suspension": "Account Suspension Threat",
    "credential_theft": "Credential Phishing",
    "prize_reward_scam": "Prize / Reward Scam",
    "general_phishing": "General Phishing / Social Engineering",
    "benign_or_low_signal": "No Specific Scam Category Detected",
}


def _load_message_model() -> None:
    """Lazy-load the trained message classification pipeline."""
    global _message_pipeline, _message_metadata, _message_load_error

    if _message_pipeline is not None or _message_load_error is not None:
        return

    try:
        if not MODEL_PATH.exists():
            _message_load_error = f"Message model file not found: {MODEL_PATH}"
            return

        import joblib

        _message_pipeline = joblib.load(MODEL_PATH)
        if METADATA_PATH.exists():
            with open(METADATA_PATH, encoding="utf-8") as f:
                _message_metadata = json.load(f)
    except Exception as exc:
        _message_load_error = f"Failed to load message model: {type(exc).__name__}: {exc}"


def extract_message_indicators(text: str) -> Dict[str, Any]:
    """Extract social-engineering phrases, scam categories, and links from text."""
    cleaned = (text or "").strip()
    lower = cleaned.lower()

    matched_categories: Dict[str, List[str]] = {}
    suspicious_phrases: List[str] = []

    for category, patterns in SCAM_PATTERNS.items():
        hits: List[str] = []
        for pat in patterns:
            m = re.search(pat, lower)
            if m:
                phrase = m.group(0)
                hits.append(phrase)
                if phrase not in suspicious_phrases:
                    suspicious_phrases.append(phrase)
        if hits:
            matched_categories[category] = hits

    urgency_hits = [phrase for phrase in URGENCY_PHRASES if phrase in lower]
    for u in urgency_hits:
        if u not in suspicious_phrases:
            suspicious_phrases.append(u)

    links = re.findall(r"https?://[^\s<>\"']+|(?:www\.)[^\s<>\"']+", cleaned, flags=re.I)

    # Determine primary scam category
    if matched_categories:
        # Prioritize high-severity categories if tied
        priority = [
            "otp_theft",
            "credential_theft",
            "payment_upi_scam",
            "bank_kyc_scam",
            "account_suspension",
            "prize_reward_scam",
        ]
        primary_key = max(
            matched_categories.keys(),
            key=lambda k: (len(matched_categories[k]), -priority.index(k) if k in priority else -99),
        )
    elif urgency_hits:
        primary_key = "general_phishing"
    else:
        primary_key = "benign_or_low_signal"

    indicators: List[str] = []
    if urgency_hits:
        indicators.append(f"Urgency or pressure language detected: {', '.join(urgency_hits[:4])}.")
    if "otp_theft" in matched_categories:
        indicators.append("References OTPs or verification codes.")
    if "bank_kyc_scam" in matched_categories:
        indicators.append("References banking or KYC verification.")
    if "payment_upi_scam" in matched_categories:
        indicators.append("References payment, UPI, QR, or refund actions.")
    if "credential_theft" in matched_categories:
        indicators.append("Requests password, login, or account verification.")
    if "account_suspension" in matched_categories:
        indicators.append("Threatens account suspension, lock, or unauthorized activity.")
    if "prize_reward_scam" in matched_categories:
        indicators.append("Promises a prize, reward, lottery, or unexpected claim.")
    if links:
        indicators.append(f"Contains {len(links)} embedded link(s) requiring destination review.")

    # Heuristic indicator score (0.0 to 1.0)
    heuristic_score = 0.08
    heuristic_score += min(0.42, 0.14 * len(matched_categories))
    if "otp_theft" in matched_categories or "credential_theft" in matched_categories:
        heuristic_score += 0.10
    heuristic_score += min(0.24, 0.08 * len(urgency_hits))
    if links and (matched_categories or urgency_hits):
        heuristic_score += 0.14
    elif links:
        heuristic_score += 0.10
    heuristic_score = min(0.95, round(heuristic_score, 4))

    return {
        "primary_category_key": primary_key,
        "scam_category": CATEGORY_LABELS.get(primary_key, "General Phishing"),
        "matched_categories": list(matched_categories.keys()),
        "suspicious_phrases": suspicious_phrases[:10],
        "social_engineering_indicators": indicators,
        "embedded_links": [lnk.rstrip(".,);]") for lnk in links[:5]],
        "heuristic_risk": heuristic_score,
    }


def classify_message(text: str, kind: str = "email") -> Dict[str, Any]:
    """
    Classify an SMS, WhatsApp message, or email using the trained ML model
    combined with structured social-engineering indicator extraction.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "available": False,
            "phishing_probability": None,
            "prediction": None,
            "confidence": None,
            "scam_category": CATEGORY_LABELS["benign_or_low_signal"],
            "suspicious_phrases": [],
            "social_engineering_indicators": ["No message text was provided."],
            "embedded_links": [],
            "heuristic_risk": 0.5,
            "error": "Empty message input.",
        }

    indicators = extract_message_indicators(cleaned)
    _load_message_model()

    if _message_load_error or _message_pipeline is None:
        return {
            "available": False,
            "phishing_probability": None,
            "prediction": None,
            "confidence": None,
            **indicators,
            "error": _message_load_error or "Message model not loaded.",
        }

    try:
        proba = _message_pipeline.predict_proba([cleaned])[0]
        # Class 0 = legitimate/ham, Class 1 = phishing/spam
        phishing_prob = float(proba[1])
        pred_label = "phishing" if phishing_prob >= 0.5 else "legitimate"
        confidence = float(max(proba))

        return {
            "available": True,
            "phishing_probability": round(phishing_prob, 4),
            "prediction": pred_label,
            "confidence": round(confidence, 4),
            **indicators,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "phishing_probability": None,
            "prediction": None,
            "confidence": None,
            **indicators,
            "error": f"Message scoring error: {type(exc).__name__}: {exc}",
        }
