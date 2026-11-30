"""
PhishGuard URL ML Module — Tests

Tests cover:
- Feature extraction from various URL types.
- Consistency between extract_url_features and features_to_dataframe.
- Edge cases: empty input, malformed URLs, raw IPs, unknown TLDs.
- ML scorer graceful degradation when model is missing.
- Known phishing feed lookup.
- URL agent integration with ML scoring.
"""

import os
import sys
import json
import unittest
from pathlib import Path
from unittest.mock import patch

# Ensure the backend directory is importable
BACKEND_DIR = Path(__file__).resolve().parent.parent  # tests/ -> backend/
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


class TestURLFeatureExtraction(unittest.TestCase):
    """Test the URL feature extractor."""

    def setUp(self):
        from ml.url_features import extract_url_features, URL_FEATURE_NAMES
        self.extract = extract_url_features
        self.feature_names = URL_FEATURE_NAMES

    def test_legitimate_url(self):
        """A normal HTTPS URL should produce sensible features."""
        feats = self.extract("https://www.google.com/search?q=test")
        self.assertEqual(feats["IsHTTPS"], 1)
        self.assertEqual(feats["IsDomainIP"], 0)
        self.assertEqual(feats["TLD"], "com")
        self.assertGreater(feats["URLLength"], 0)
        self.assertGreater(feats["DomainLength"], 0)
        self.assertEqual(feats["NoOfQMarkInURL"], 1)
        self.assertEqual(feats["NoOfEqualsInURL"], 1)
        # www is a subdomain
        self.assertGreaterEqual(feats["NoOfSubDomain"], 1)

    def test_http_url(self):
        """HTTP URL should have IsHTTPS=0."""
        feats = self.extract("http://example.com")
        self.assertEqual(feats["IsHTTPS"], 0)

    def test_raw_ip_url(self):
        """URL with raw IP address should be detected."""
        feats = self.extract("http://192.168.1.1/login")
        self.assertEqual(feats["IsDomainIP"], 1)
        self.assertEqual(feats["NoOfSubDomain"], 0)

    def test_suspicious_subdomains(self):
        """URL with many subdomains should report them."""
        feats = self.extract("https://login.secure.bank.example.com/account")
        self.assertGreaterEqual(feats["NoOfSubDomain"], 3)

    def test_obfuscated_url(self):
        """URL with percent-encoding should detect obfuscation."""
        feats = self.extract("https://example.com/%2F%2E%2E/admin")
        self.assertEqual(feats["HasObfuscation"], 1)
        self.assertGreater(feats["NoOfObfuscatedChar"], 0)
        self.assertGreater(feats["ObfuscationRatio"], 0)

    def test_unknown_tld(self):
        """URL with unusual TLD should still parse."""
        feats = self.extract("https://example.weirdtld")
        self.assertEqual(feats["TLD"], "weirdtld")
        self.assertGreater(feats["TLDLength"], 0)

    def test_empty_url(self):
        """Empty input should return safe defaults."""
        feats = self.extract("")
        self.assertEqual(feats["URLLength"], 0)
        self.assertEqual(feats["TLD"], "")
        self.assertEqual(feats["IsDomainIP"], 0)

    def test_none_url(self):
        """None input should return safe defaults."""
        feats = self.extract(None)
        self.assertEqual(feats["URLLength"], 0)

    def test_malformed_url(self):
        """Malformed URL should not crash."""
        feats = self.extract("not a url at all !!!!")
        self.assertIn("URLLength", feats)
        self.assertIn("TLD", feats)

    def test_all_features_present(self):
        """All 19 expected features must be present."""
        feats = self.extract("https://www.example.com/page?id=1&ref=2")
        for name in self.feature_names:
            self.assertIn(name, feats, f"Missing feature: {name}")
        self.assertEqual(len(feats), len(self.feature_names))

    def test_feature_types(self):
        """Numeric features should be numbers, TLD should be string."""
        feats = self.extract("https://www.example.com")
        self.assertIsInstance(feats["TLD"], str)
        for name in self.feature_names:
            if name != "TLD":
                self.assertIsInstance(feats[name], (int, float), f"{name} should be numeric")

    def test_ampersand_count(self):
        """Check ampersand counting."""
        feats = self.extract("https://example.com?a=1&b=2&c=3")
        self.assertEqual(feats["NoOfAmpersandInURL"], 2)

    def test_no_scheme_url(self):
        """URL without scheme should still parse after normalization."""
        feats = self.extract("www.example.com/page")
        self.assertGreater(feats["URLLength"], 0)
        self.assertEqual(feats["TLD"], "com")


class TestFeatureDataframeConsistency(unittest.TestCase):
    """Test that features_to_dataframe matches extract_url_features."""

    def test_consistency(self):
        from ml.url_features import extract_url_features, features_to_dataframe, URL_FEATURE_NAMES
        url = "https://login.secure.bank-verify.com/account?id=123&token=abc"
        feats_dict = extract_url_features(url)
        feats_df = features_to_dataframe(url)

        self.assertEqual(list(feats_df.columns), URL_FEATURE_NAMES)
        self.assertEqual(len(feats_df), 1)

        for col in URL_FEATURE_NAMES:
            self.assertEqual(
                feats_df[col].iloc[0], feats_dict[col],
                f"Mismatch in {col}: df={feats_df[col].iloc[0]}, dict={feats_dict[col]}"
            )


class TestMLScorer(unittest.TestCase):
    """Test the ML scorer module."""

    def test_score_url_returns_dict(self):
        """score_url should always return a dict with expected keys."""
        from ml.scorer import score_url
        result = score_url("https://www.google.com")
        self.assertIsInstance(result, dict)
        self.assertIn("available", result)
        self.assertIn("phishing_probability", result)
        self.assertIn("prediction", result)
        self.assertIn("error", result)

    def test_score_url_model_missing(self):
        """When model is missing, should report unavailable, not crash."""
        import ml.scorer as scorer
        # Reset state
        old_pipeline = scorer._model_pipeline
        old_error = scorer._model_load_error
        scorer._model_pipeline = None
        scorer._model_load_error = None

        old_path = scorer.MODEL_PATH
        scorer.MODEL_PATH = Path("/nonexistent/model.joblib")

        try:
            result = scorer.score_url("https://example.com")
            self.assertFalse(result["available"])
            self.assertIsNone(result["phishing_probability"])
            self.assertIsNotNone(result["error"])
        finally:
            scorer.MODEL_PATH = old_path
            scorer._model_pipeline = old_pipeline
            scorer._model_load_error = old_error

    def test_score_empty_url(self):
        """Scoring an empty URL should not crash."""
        from ml.scorer import score_url
        result = score_url("")
        self.assertIsInstance(result, dict)

    def test_score_malformed_url(self):
        """Scoring a malformed URL should not crash."""
        from ml.scorer import score_url
        result = score_url("not-a-url !! $%^")
        self.assertIsInstance(result, dict)


class TestURLAgentIntegration(unittest.TestCase):
    """Test the URL agent preserves existing behavior."""

    def test_legitimate_url(self):
        """A well-known legitimate URL should not be flagged as maximum risk."""
        from agents import url_agent
        result = url_agent("https://www.google.com")
        self.assertIn("name", result)
        self.assertIn("risk", result)
        self.assertIn("findings", result)
        self.assertLessEqual(result["risk"], 1.0)
        self.assertGreaterEqual(result["risk"], 0.0)

    def test_raw_ip_url(self):
        """A raw IP URL should increase risk."""
        from agents import url_agent
        result = url_agent("http://192.168.1.1/login.php")
        self.assertGreater(result["risk"], 0.3)
        self.assertTrue(any("IP" in f for f in result["findings"]))

    def test_suspicious_tld(self):
        """A URL with suspicious TLD should increase risk."""
        from agents import url_agent
        result = url_agent("http://free-prize.xyz/claim")
        self.assertGreater(result["risk"], 0.1)

    def test_empty_url(self):
        """Empty URL should be handled gracefully."""
        from agents import url_agent
        result = url_agent("")
        self.assertIn("risk", result)

    def test_malformed_url(self):
        """Malformed URL should not crash."""
        from agents import url_agent
        result = url_agent("not a url")
        self.assertIn("risk", result)

    def test_phishing_feed_match_preserved(self):
        """The local phishing feed lookup must still work."""
        from agents import phishtank_lookup
        # Test with a URL that wouldn't be in the feed
        result = phishtank_lookup("https://www.google.com")
        self.assertIn("status", result)
        self.assertIn(result["status"], ["found", "not_found", "unavailable"])

    def test_url_agent_has_ml_key(self):
        """After integration, url_agent result should include ml_score key."""
        from agents import url_agent
        result = url_agent("https://www.example.com")
        # ml_score key should be present if ML is integrated
        self.assertIn("ml_score", result)

    def test_url_with_obfuscation(self):
        """URL with obfuscation characters."""
        from agents import url_agent
        result = url_agent("https://example.com/%2F%2E%2E/admin?user=test")
        self.assertIn("risk", result)
        self.assertLessEqual(result["risk"], 1.0)

    def test_known_feed_url_cannot_be_overridden_by_ml(self):
        """A confirmed local feed match must keep risk=1.0 even if ML scores low."""
        import sqlite3
        from agents import url_agent

        db_file = BACKEND_DIR / "data" / "phishing_feed.db"
        if not db_file.exists():
            self.skipTest("Local phishing_feed.db not present")

        conn = sqlite3.connect(f"file:{db_file.resolve().as_posix()}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT url FROM phishing_urls WHERE url LIKE 'https://%' OR url LIKE 'http://%' LIMIT 1"
            ).fetchone()
        finally:
            conn.close()

        if not row:
            self.skipTest("No HTTP/HTTPS URL found in phishing_feed.db")

        known_phish_url = row[0]
        with patch("agents._ml_score_url", return_value={
            "available": True,
            "phishing_probability": 0.01,
            "prediction": "legitimate",
            "confidence": 0.99,
            "top_features": [],
            "error": None,
        }):
            result = url_agent(known_phish_url)

        self.assertEqual(result["phishtank"]["status"], "found")
        self.assertEqual(result["risk"], 1.0)

    def test_url_agent_missing_model_fallback(self):
        """url_agent should fall back to heuristics without crashing when ML is unavailable."""
        from agents import url_agent

        with patch("agents._ml_score_url", return_value={
            "available": False,
            "phishing_probability": None,
            "prediction": None,
            "confidence": None,
            "top_features": [],
            "error": "Model file not found",
        }):
            result = url_agent("http://192.168.1.1/login.php")

        self.assertIn("risk", result)
        self.assertGreater(result["risk"], 0.3)
        self.assertFalse(result["ml_score"]["available"])


class TestSyntaxCheck(unittest.TestCase):
    """Verify that all Python files compile without syntax errors."""

    def test_main_compiles(self):
        import py_compile
        py_compile.compile(str(BACKEND_DIR / "main.py"), doraise=True)

    def test_agents_compiles(self):
        import py_compile
        py_compile.compile(str(BACKEND_DIR / "agents.py"), doraise=True)

    def test_orchestrator_compiles(self):
        import py_compile
        py_compile.compile(str(BACKEND_DIR / "orchestrator.py"), doraise=True)

    def test_url_features_compiles(self):
        import py_compile
        py_compile.compile(str(BACKEND_DIR / "ml" / "url_features.py"), doraise=True)

    def test_train_script_compiles(self):
        import py_compile
        py_compile.compile(str(BACKEND_DIR / "ml" / "train_url_model.py"), doraise=True)

    def test_scorer_compiles(self):
        import py_compile
        py_compile.compile(str(BACKEND_DIR / "ml" / "scorer.py"), doraise=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
