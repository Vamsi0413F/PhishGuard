"""End-to-end FastAPI smoke test for PhishGuard (Part 1 + Part 2)."""

import base64
import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import app

client = TestClient(app)


def _sample_shot_b64(text_lines):
    img = Image.new("RGB", (800, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 40
    for line in text_lines:
        draw.text((30, y), line, fill=(0, 0, 0))
        y += 45
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# 1. Health & Frontend
r_health = client.get("/health")
assert r_health.status_code == 200, r_health.text
print("Health:", r_health.status_code, r_health.json())

r_front = client.get("/")
assert r_front.status_code == 200 and "PhishGuard" in r_front.text
print("Frontend /:", r_front.status_code, "OK")

# 2. Legitimate URL
r_legit = client.post("/analyze", json={"type": "url", "content": "https://www.google.com"})
assert r_legit.status_code == 200, r_legit.text
d_legit = r_legit.json()
print("Legit URL:", d_legit["verdict"], "trust=", d_legit["trust_score"], "risk=", d_legit["risk_score"], "rag_refs=", len(d_legit["rag_references"]))
assert d_legit["verdict"] == "safe"

# 3. Suspicious SMS
r_sms = client.post("/analyze", json={
    "type": "sms",
    "content": "URGENT: Your SBI account is suspended. Complete KYC within 24 hours: http://sbi-kyc-update.top/login",
})
assert r_sms.status_code == 200, r_sms.text
d_sms = r_sms.json()
print("Phishing SMS:", d_sms["verdict"], "trust=", d_sms["trust_score"], "category=", d_sms["threat_category"], "rag_refs=", len(d_sms["rag_references"]))
assert d_sms["verdict"] in ("suspicious", "dangerous")

# 4. Email
r_email = client.post("/analyze", json={
    "type": "email",
    "content": "Subject: Weekly sync\n\nHi team, here are the notes from today's meeting.",
})
assert r_email.status_code == 200, r_email.text
d_email = r_email.json()
print("Legit Email:", d_email["verdict"], "trust=", d_email["trust_score"])

# 5. Screenshot (valid)
shot_b64 = _sample_shot_b64(["PayPal Account Suspended", "Enter your OTP and password immediately"])
r_shot = client.post("/analyze", json={
    "type": "screenshot",
    "content": "",
    "image_b64": shot_b64,
    "image_mime": "image/png",
})
assert r_shot.status_code == 200, r_shot.text
d_shot = r_shot.json()
print("Screenshot:", d_shot["verdict"], "trust=", d_shot["trust_score"], "category=", d_shot["threat_category"])

# 6. Oversized screenshot (> 5 MB)
oversized_b64 = base64.b64encode(b"x" * (5 * 1024 * 1024 + 100)).decode("ascii")
r_big = client.post("/analyze", json={
    "type": "screenshot",
    "content": "",
    "image_b64": oversized_b64,
    "image_mime": "image/png",
})
assert r_big.status_code == 413, r_big.status_code
print("Oversized image rejection:", r_big.status_code, "OK")

print("\nALL SMOKE TESTS PASSED!")
