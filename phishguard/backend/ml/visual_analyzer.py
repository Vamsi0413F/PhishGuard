"""
PhishGuard Visual & Screenshot Phishing Analyzer.

Provides local, non-executing screenshot inspection using Pillow + Tesseract OCR
to complement Gemini Vision (and act as a reliable fallback when Gemini is
unavailable).

Capabilities:
- Safe image validation (PNG/JPEG, pixel limit against decompression bombs).
- OCR text extraction via Tesseract (if available).
- Detection of OTP requests, fake KYC/bank alerts, payment/UPI prompts,
  urgency messaging, suspicious login/verification forms, and brand mentions
  combined with risk indicators.
- Explicitly avoids classifying an image as malicious solely because it
  contains a bank logo, brand name, or login form.
"""

from __future__ import annotations

import base64
import io
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageOps

from ml.message_classifier import classify_message, extract_message_indicators

# Guard against decompression bombs
Image.MAX_IMAGE_PIXELS = 25_000_000

_DEFAULT_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]

BRANDS = [
    "paypal", "google", "microsoft", "apple", "amazon", "netflix", "facebook",
    "instagram", "sbi", "hdfc", "icici", "axis", "paytm", "phonepe", "gpay",
    "irctc", "flipkart", "whatsapp", "dhl", "fedex",
]


def _find_tesseract() -> Optional[str]:
    """Locate tesseract executable without modifying system security."""
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in _DEFAULT_TESSERACT_PATHS:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _extract_ocr_text(image: Image.Image) -> Dict[str, Any]:
    """Run Tesseract OCR on a preprocessed grayscale image."""
    tess_cmd = _find_tesseract()
    if not tess_cmd:
        return {"available": False, "text": "", "error": "Tesseract OCR executable not found."}

    try:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = tess_cmd
        # Convert to grayscale and lightly upscale small screenshots for better OCR
        gray = ImageOps.grayscale(image)
        w, h = gray.size
        if max(w, h) < 1000:
            scale = 2
            gray = gray.resize((w * scale, h * scale), Image.Resampling.LANCZOS)

        text = pytesseract.image_to_string(gray, timeout=15) or ""
        return {"available": True, "text": text.strip(), "error": None}
    except Exception as exc:
        return {
            "available": False,
            "text": "",
            "error": f"OCR failed: {type(exc).__name__}: {exc}",
        }


def analyze_screenshot_local(
    image_b64: str,
    image_mime: str = "image/png",
    associated_url: str = "",
) -> Dict[str, Any]:
    """
    Validate a base64 screenshot and perform local OCR + phishing indicator analysis.

    Returns a structured dictionary with image metadata, OCR results,
    detected visual/text risk indicators, and a conservative heuristic risk score.
    """
    try:
        image_bytes = base64.b64decode(image_b64, validate=True)
        if not image_bytes:
            return {"valid": False, "error": "The screenshot is empty.", "findings": ["Empty image data."]}
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format not in ("PNG", "JPEG"):
                return {
                    "valid": False,
                    "error": f"Unsupported image format: {img_format or 'unknown'}.",
                    "findings": ["Only PNG and JPEG screenshots are supported."],
                }
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size
    except Exception as exc:
        return {
            "valid": False,
            "error": f"Invalid image data: {type(exc).__name__}: {exc}",
            "findings": ["The uploaded file could not be decoded as a valid PNG or JPEG image."],
        }

    ocr_res = _extract_ocr_text(rgb_img)
    ocr_text = ocr_res.get("text", "")
    findings: List[str] = []
    risk = 0.0
    scam_category = "No Specific Scam Category Detected"
    detected_brands: List[str] = []

    if ocr_res["available"]:
        if ocr_text:
            lower = ocr_text.lower()
            detected_brands = [b for b in BRANDS if re.search(rf"\b{re.escape(b)}\b", lower)]

            indicators = extract_message_indicators(ocr_text)
            scam_category = indicators["scam_category"]
            matched_cats = indicators["matched_categories"]
            suspicious_phrases = indicators["suspicious_phrases"]

            # Login / form cues alone are NOT malicious
            has_login_cue = bool(re.search(r"\b(sign in|log in|login|username|email)\b", lower))
            has_high_risk_cue = bool(
                set(matched_cats)
                & {"otp_theft", "bank_kyc_scam", "payment_upi_scam", "account_suspension", "credential_theft", "prize_reward_scam"}
            )

            # Check for URL/brand mismatch if an associated URL was supplied
            url_brand_mismatch = False
            if associated_url and detected_brands:
                assoc_lower = associated_url.lower()
                if not any(b in assoc_lower for b in detected_brands):
                    url_brand_mismatch = True
                    risk += 0.35
                    findings.append(
                        f"Screenshot mentions brand(s) ({', '.join(detected_brands[:3])}) "
                        "that do not match the supplied website address."
                    )

            # Run ML text classifier on OCR text if enough words exist
            ml_prob = None
            if len(ocr_text.split()) >= 5:
                ml_res = classify_message(ocr_text, kind="screenshot")
                if ml_res.get("available") and ml_res.get("phishing_probability") is not None:
                    ml_prob = ml_res["phishing_probability"]

            if has_high_risk_cue:
                risk += min(0.55, indicators["heuristic_risk"])
                for ind in indicators["social_engineering_indicators"][:4]:
                    findings.append(f"OCR text check: {ind}")
            elif has_login_cue and detected_brands:
                # Login form + brand alone -> low/neutral informational finding, not malicious
                risk = max(risk, 0.15)
                findings.append(
                    f"OCR detected login-related text referencing {', '.join(detected_brands[:3])}. "
                    "A login form alone is not proof of phishing; verify the website domain carefully."
                )
            elif detected_brands:
                risk = max(risk, 0.10)
                findings.append(
                    f"OCR detected brand reference(s): {', '.join(detected_brands[:3])}."
                )

            if ml_prob is not None:
                # Blend conservatively since OCR text on UI screenshots can be noisy
                risk = min(1.0, max(risk, 0.45 * risk + 0.55 * ml_prob))
                findings.append(
                    f"OCR text classifier indicator: {round(ml_prob * 100, 1)}% "
                    f"(extracted {len(ocr_text.split())} words)."
                )

            if not findings:
                risk = 0.12
                findings.append(
                    f"OCR extracted {len(ocr_text.split())} words with no strong phishing phrases."
                )

            if suspicious_phrases:
                findings.append(f"Flagged OCR phrases: {', '.join(suspicious_phrases[:6])}.")
        else:
            risk = None  # Cannot assess visually without Gemini if OCR found no text
            findings.append("OCR ran on the screenshot but no readable text was detected.")
    else:
        risk = None
        findings.append(f"Local OCR was unavailable ({ocr_res.get('error', 'unknown error')}).")

    return {
        "valid": True,
        "image_info": {"format": img_format, "width": width, "height": height},
        "ocr_available": ocr_res["available"],
        "ocr_text_preview": ocr_text[:400] if ocr_text else "",
        "detected_brands": detected_brands,
        "scam_category": scam_category,
        "risk": round(min(1.0, risk), 4) if isinstance(risk, float) else None,
        "findings": findings,
        "error": None,
    }
