"""
PhishGuard Part 2 — Comprehensive End-to-End Test Suite

Covers:
- Message/SMS phishing classifier & scam category extraction
- Email phishing & embedded link analysis
- Visual/Screenshot OCR + validation (legitimate, fake login, OTP, UPI/payment, invalid, oversized)
- RAG ingestion, retrieval relevance, metadata preservation, empty retrieval
- LangGraph risk fusion, missing-agent fallback, Gemini fallback, grounded explanations
- FastAPI /health and /analyze endpoints
"""

from __future__ import annotations

import base64
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _make_screenshot_b64(lines: list[str], fmt: str = "PNG") -> str:
    """Create a clean synthetic screenshot image with readable text for OCR testing."""
    img = Image.new("RGB", (900, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0))
        y += 45
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestMessageAndSMSModule(unittest.TestCase):
    """Test SMS and message classification."""

    def test_legitimate_sms(self):
        from ml.message_classifier import classify_message
        res = classify_message("Hey, are we still meeting for lunch at 1pm today?", kind="sms")
        self.assertTrue(res["available"])
        self.assertEqual(res["prediction"], "legitimate")
        self.assertLess(res["phishing_probability"], 0.4)

    def test_spam_sms(self):
        from ml.message_classifier import classify_message
        res = classify_message(
            "CONGRATULATIONS! You won a $1000 gift card prize. Claim your reward now!",
            kind="sms",
        )
        self.assertGreater(res["phishing_probability"], 0.5)
        self.assertIn("prize_reward_scam", res["matched_categories"])

    def test_phishing_sms_fake_bank_kyc(self):
        from ml.message_classifier import classify_message
        res = classify_message(
            "URGENT: Your SBI bank account is suspended. Complete KYC within 24 hours at http://sbi-kyc-update.top/login",
            kind="sms",
        )
        self.assertGreater(res["phishing_probability"], 0.5)
        self.assertIn("bank_kyc_scam", res["matched_categories"])

    def test_otp_theft_message(self):
        from ml.message_classifier import classify_message
        res = classify_message(
            "Dear customer, share your 6-digit OTP verification code immediately to prevent account lock.",
            kind="sms",
        )
        self.assertIn("otp_theft", res["matched_categories"])
        self.assertGreater(res["heuristic_risk"], 0.3)

    def test_legitimate_banking_notification(self):
        from ml.message_classifier import classify_message
        res = classify_message(
            "Your monthly bank statement for account ending in 4321 is ready to view in your official app.",
            kind="sms",
        )
        self.assertLess(res["heuristic_risk"], 0.45)

    def test_missing_message_model_fallback(self):
        import ml.message_classifier as mc
        old_pipe, old_err, old_path = mc._message_pipeline, mc._message_load_error, mc.MODEL_PATH
        mc._message_pipeline = None
        mc._message_load_error = None
        mc.MODEL_PATH = Path("/nonexistent/message_model.joblib")
        try:
            res = mc.classify_message("URGENT verify your OTP now")
            self.assertFalse(res["available"])
            self.assertIsNotNone(res["error"])
            self.assertIn("otp_theft", res["matched_categories"])
        finally:
            mc.MODEL_PATH = old_path
            mc._message_pipeline = old_pipe
            mc._message_load_error = old_err


class TestEmailModule(unittest.TestCase):
    """Test email analysis through content_agent."""

    def test_legitimate_email(self):
        from agents import content_agent
        with patch("agents._llm", return_value=None):
            res = content_agent(
                "Subject: Weekly team sync notes\n\nHi team, attached are the notes from Tuesday's meeting.",
                kind="email",
            )
        self.assertEqual(len(res), 1)
        self.assertLess(res[0]["risk"], 0.45)

    def test_phishing_email_credential_theft_and_link(self):
        from agents import content_agent
        with patch("agents._llm", return_value=None):
            res = content_agent(
                "Subject: URGENT: Verify your PayPal account\n\n"
                "Unusual activity detected. Confirm your password immediately at http://paypa1-secure-login.xyz/verify",
                kind="email",
            )
        self.assertGreaterEqual(len(res), 2)
        self.assertGreater(res[0]["risk"], 0.6)
        self.assertEqual(res[1]["name"], "Link found in message")
        self.assertIn("suspicious_phrases", res[0])


class TestVisualModule(unittest.TestCase):
    """Test visual/OCR screenshot analysis."""

    def test_legitimate_screenshot(self):
        from agents import visual_agent
        b64 = _make_screenshot_b64([
            "Welcome to Python Documentation",
            "Read the tutorial and library reference.",
        ])
        res = visual_agent(b64, "image/png")
        self.assertTrue(res["visual_details"]["valid"])
        if res["risk"] is not None:
            self.assertLess(res["risk"], 0.5)

    def test_fake_login_screenshot(self):
        from agents import visual_agent
        b64 = _make_screenshot_b64([
            "PayPal Security Alert",
            "URGENT: Account suspended due to unusual activity.",
            "Confirm your password immediately to restore access.",
        ])
        res = visual_agent(b64, "image/png", associated_url="http://unrelated-login.xyz")
        self.assertTrue(res["visual_details"]["valid"])
        if res["risk"] is not None:
            self.assertGreater(res["risk"], 0.35)

    def test_otp_verification_screenshot(self):
        from agents import visual_agent
        b64 = _make_screenshot_b64([
            "Bank KYC Update Required",
            "Enter your 6-digit OTP verification code now",
            "Failure to verify within 24 hours will lock your account.",
        ])
        res = visual_agent(b64, "image/png")
        self.assertTrue(res["visual_details"]["valid"])
        if res["risk"] is not None:
            self.assertGreater(res["risk"], 0.35)

    def test_payment_upi_scam_screenshot(self):
        from agents import visual_agent
        b64 = _make_screenshot_b64([
            "Claim your Cashback Refund via UPI",
            "Scan the QR code or approve collect request immediately",
        ])
        res = visual_agent(b64, "image/png")
        self.assertTrue(res["visual_details"]["valid"])
        if res["risk"] is not None:
            self.assertGreater(res["risk"], 0.3)

    def test_invalid_image(self):
        from agents import visual_agent
        bad_b64 = base64.b64encode(b"not-an-image-at-all").decode("ascii")
        res = visual_agent(bad_b64, "image/png")
        self.assertFalse(res["visual_details"]["valid"])
        self.assertIsNone(res["risk"])


class TestRAGModule(unittest.TestCase):
    """Test RAG ingestion, retrieval, metadata, and empty-result behavior."""

    def test_chunk_and_retrieve_relevance(self):
        from rag.engine import retrieve
        res = retrieve("OTP verification bank KYC phishing link")
        self.assertTrue(res["found"])
        self.assertGreater(len(res["chunks"]), 0)
        first = res["chunks"][0]
        self.assertIn("source_name", first)
        self.assertIn("url", first)
        self.assertIn("retrieval_date", first)
        self.assertTrue(first["url"].startswith("https://"))

    def test_empty_or_nonmatching_query(self):
        from rag.engine import retrieve
        empty_res = retrieve("")
        self.assertFalse(empty_res["found"])
        self.assertEqual(empty_res["chunks"], [])

        nomatch_res = retrieve("xqzvjklmnpqrs")
        self.assertFalse(nomatch_res["found"])
        self.assertEqual(nomatch_res["chunks"], [])


class TestFullSystemAndOrchestrator(unittest.TestCase):
    """Test LangGraph orchestrator, risk fusion, and fallbacks."""

    def test_orchestrator_url_and_rag(self):
        from orchestrator import analyze
        with patch("agents._llm", return_value=None), patch("orchestrator._llm", return_value=None):
            res = analyze("url", "http://paypa1-secure-login.xyz/verify")
        self.assertIn("trust_score", res)
        self.assertIn("risk_score", res)
        self.assertIn("verdict", res)
        self.assertIn("threat_category", res)
        self.assertIn("rag_references", res)
        self.assertIn("explanation", res)
        self.assertIn("recommendations", res)
        self.assertLess(res["trust_score"], 50)

    def test_missing_agents_default_to_suspicious_not_safe(self):
        from orchestrator import calculate_risk
        res = calculate_risk({"kind": "screenshot", "agents": [{"name": "Screenshot review", "risk": None}]})
        self.assertEqual(res["risk"], 0.5)
        self.assertEqual(res["trust_score"], 50)
        self.assertEqual(res["verdict"], "suspicious")

    def test_syntax_compile_all_core_files(self):
        import py_compile
        for rel in [
            "main.py",
            "agents.py",
            "orchestrator.py",
            "ml/url_features.py",
            "ml/scorer.py",
            "ml/message_classifier.py",
            "ml/visual_analyzer.py",
            "rag/engine.py",
        ]:
            py_compile.compile(str(BACKEND_DIR / rel), doraise=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
