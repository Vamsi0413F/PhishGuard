"""
URL Feature Extractor for PhishGuard ML Module.

Extracts features from a URL string that match the PhiUSIIL dataset schema.
These features are computable from the URL alone — no website visit is needed.

Feature justification (all derivable from URL string at inference time):
  - URLLength: Total length of the URL string.
  - DomainLength: Length of the domain/hostname portion.
  - IsDomainIP: Whether the domain is a raw IP address (1) or not (0).
  - TLD: The top-level domain (e.g., 'com', 'xyz').
  - TLDLength: Character length of the TLD.
  - NoOfSubDomain: Number of subdomain levels (e.g., a.b.example.com has 2).
  - HasObfuscation: Whether URL-encoded characters (%xx) are present.
  - NoOfObfuscatedChar: Count of URL-encoded character sequences.
  - ObfuscationRatio: Ratio of obfuscated characters to URL length.
  - NoOfLettersInURL: Count of alphabetic characters in the URL.
  - LetterRatioInURL: Ratio of letters to total URL length.
  - NoOfDegitsInURL: Count of digit characters in the URL (original spelling).
  - DegitRatioInURL: Ratio of digits to total URL length.
  - NoOfEqualsInURL: Count of '=' characters.
  - NoOfQMarkInURL: Count of '?' characters.
  - NoOfAmpersandInURL: Count of '&' characters.
  - NoOfOtherSpecialCharsInURL: Count of special characters not in the above.
  - SpacialCharRatioInURL: Ratio of all special characters to URL length.
  - IsHTTPS: Whether the URL scheme is HTTPS (1) or not (0).
"""

import re
from urllib.parse import urlparse
from typing import Dict, Any, List


# The 19 features used for the ML model, in canonical order.
# Names match the PhiUSIIL dataset exactly (including original spelling).
URL_FEATURE_NAMES: List[str] = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLD",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

# Features that are numeric (all except TLD, which is categorical)
NUMERIC_FEATURES: List[str] = [f for f in URL_FEATURE_NAMES if f != "TLD"]
CATEGORICAL_FEATURES: List[str] = ["TLD"]

# Characters considered "special" for ratio calculations.
# Letters and digits are excluded; common URL structural chars are special.
_SPECIAL_CHARS = set("!@#$%^&*()-_=+[]{}|;:'\",.<>?/\\~`")


def _normalise_url(url: str) -> str:
    """Add a scheme if missing so urlparse works correctly."""
    url = (url or "").strip()
    if not url:
        return ""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", url):
        url = "http://" + url
    return url


def _is_ip_address(hostname: str) -> bool:
    """Check if hostname is a raw IPv4 or IPv6 address."""
    if not hostname:
        return False
    # IPv4
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", hostname):
        return True
    # IPv6 (with or without brackets)
    stripped = hostname.strip("[]")
    if ":" in stripped and re.fullmatch(r"[0-9a-fA-F:]+", stripped):
        return True
    return False


def extract_url_features(url: str) -> Dict[str, Any]:
    """
    Extract the 19 URL-based features from a URL string.

    Parameters
    ----------
    url : str
        The URL to analyse. Need not include a scheme.

    Returns
    -------
    dict
        Feature name → value mapping matching the PhiUSIIL schema.
        TLD is returned as a string; all others are numeric.
    """
    normalised = _normalise_url(url)
    if not normalised:
        return _empty_features()

    try:
        parsed = urlparse(normalised)
    except Exception:
        return _empty_features()

    hostname = (parsed.hostname or "").lower().strip(".")
    full_url = normalised  # use the normalised form for counting

    url_length = len(full_url)

    # --- Domain ---
    domain_length = len(hostname)
    is_domain_ip = 1 if _is_ip_address(hostname) else 0

    # --- TLD ---
    parts = hostname.split(".") if hostname else []
    tld = parts[-1] if parts else ""
    tld_length = len(tld)

    # --- Subdomains ---
    # For a.b.example.com the registrable domain is example.com (2 parts),
    # so subdomain count = total parts - 2 (minimum 0).
    no_of_subdomain = max(0, len(parts) - 2) if not is_domain_ip else 0

    # --- Obfuscation (percent-encoded characters) ---
    obfuscated_chars = re.findall(r"%[0-9A-Fa-f]{2}", full_url)
    no_of_obfuscated_char = len(obfuscated_chars)
    has_obfuscation = 1 if no_of_obfuscated_char > 0 else 0
    obfuscation_ratio = (no_of_obfuscated_char * 3) / url_length if url_length > 0 else 0.0

    # --- Character counts ---
    no_of_letters = sum(1 for c in full_url if c.isalpha())
    letter_ratio = no_of_letters / url_length if url_length > 0 else 0.0

    no_of_digits = sum(1 for c in full_url if c.isdigit())
    digit_ratio = no_of_digits / url_length if url_length > 0 else 0.0

    # --- Specific special characters ---
    no_of_equals = full_url.count("=")
    no_of_qmark = full_url.count("?")
    no_of_ampersand = full_url.count("&")

    # Other special characters: not letters, not digits, not =, ?, &
    counted_specials = {"=", "?", "&"}
    no_of_other_special = sum(
        1 for c in full_url
        if not c.isalnum() and c not in counted_specials
    )

    total_special = no_of_equals + no_of_qmark + no_of_ampersand + no_of_other_special
    special_char_ratio = total_special / url_length if url_length > 0 else 0.0

    # --- HTTPS ---
    is_https = 1 if (parsed.scheme or "").lower() == "https" else 0

    return {
        "URLLength": url_length,
        "DomainLength": domain_length,
        "IsDomainIP": is_domain_ip,
        "TLD": tld,
        "TLDLength": tld_length,
        "NoOfSubDomain": no_of_subdomain,
        "HasObfuscation": has_obfuscation,
        "NoOfObfuscatedChar": no_of_obfuscated_char,
        "ObfuscationRatio": round(obfuscation_ratio, 6),
        "NoOfLettersInURL": no_of_letters,
        "LetterRatioInURL": round(letter_ratio, 6),
        "NoOfDegitsInURL": no_of_digits,
        "DegitRatioInURL": round(digit_ratio, 6),
        "NoOfEqualsInURL": no_of_equals,
        "NoOfQMarkInURL": no_of_qmark,
        "NoOfAmpersandInURL": no_of_ampersand,
        "NoOfOtherSpecialCharsInURL": no_of_other_special,
        "SpacialCharRatioInURL": round(special_char_ratio, 6),
        "IsHTTPS": is_https,
    }


def _empty_features() -> Dict[str, Any]:
    """Return a feature dict with safe defaults for empty / unparseable URLs."""
    return {
        "URLLength": 0,
        "DomainLength": 0,
        "IsDomainIP": 0,
        "TLD": "",
        "TLDLength": 0,
        "NoOfSubDomain": 0,
        "HasObfuscation": 0,
        "NoOfObfuscatedChar": 0,
        "ObfuscationRatio": 0.0,
        "NoOfLettersInURL": 0,
        "LetterRatioInURL": 0.0,
        "NoOfDegitsInURL": 0,
        "DegitRatioInURL": 0.0,
        "NoOfEqualsInURL": 0,
        "NoOfQMarkInURL": 0,
        "NoOfAmpersandInURL": 0,
        "NoOfOtherSpecialCharsInURL": 0,
        "SpacialCharRatioInURL": 0.0,
        "IsHTTPS": 0,
    }


def features_to_dataframe(url: str):
    """
    Convenience: extract features and return a single-row pandas DataFrame
    with the same column order and types used during training.
    """
    import pandas as pd
    feats = extract_url_features(url)
    df = pd.DataFrame([feats])
    # Ensure column order matches training
    df = df[URL_FEATURE_NAMES]
    return df
