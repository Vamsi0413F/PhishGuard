# PhishGuard — Technical Report

## 1. Problem Statement
Phishing attacks increasingly span multiple channels—malicious URLs, SMS/WhatsApp smishing, deceptive emails, and spoofed login or payment screenshots. Single-signal detectors (such as static blocklists or isolated keyword rules) suffer from high false negatives on zero-day links and lack actionable, evidence-backed explanations for end users. PhishGuard addresses this by combining machine learning classifiers, local threat intelligence, optical character recognition (OCR), optional multimodal LLM analysis, and Retrieval-Augmented Generation (RAG) within a unified LangGraph orchestration pipeline.

## 2. Research Objectives
1. Develop a URL-string-only phishing classifier using shared training/inference feature extraction without visiting untrusted URLs.
2. Develop a multi-source text phishing classifier for SMS, WhatsApp-style messages, and emails with scam-category extraction.
3. Combine local OCR-based screenshot inspection with optional Gemini Vision analysis while avoiding false positives on legitimate login pages.
4. Implement a local, verifiable RAG knowledge engine grounded in authoritative public cybersecurity guidance.
5. Fuse multi-agent signals into a normalized risk indicator (`[0, 1]`) and trust indicator (`0–100`) with graceful degradation when external APIs or model files are unavailable.

## 3. System Architecture
```
Frontend (phishguard/frontend/index.html)
   │  POST /analyze (url | email | sms | screenshot)
   ▼
FastAPI Backend (phishguard/backend/main.py)
   │
   ▼
LangGraph Orchestrator (phishguard/backend/orchestrator.py)
   ├── 1. detection
   │     ├── url_agent: URL ML (LightGBM) + Heuristics + WHOIS + SQLite Threat Feed
   │     ├── content_agent: Message ML (Calibrated LinearSVC) + Scam Indicators + Gemini + url_agent on links
   │     └── visual_agent: Pillow validation + Tesseract OCR + Message ML/Heuristics + Gemini Vision
   ├── 2. risk_calculation
   │     └── Weighted normalized fusion, link-aggregation (anti-double-counting), feed-match floor (>=0.92)
   ├── 3. knowledge_retrieval
   │     └── Local RAG Engine (TF-IDF cosine index over 5 verified cybersecurity sources, 70 chunks)
   └── 4. explanation
         └── RAG-grounded Gemini explanation (or structured local template fallback) + practical recommendations
```

## 4. Dataset Descriptions and Sources
### A. URL Dataset (Part 1)
- **Dataset**: PhiUSIIL Phishing URL (Website), UCI ML Repository ID `967`.
- **Citation**: A. Prasad & S. Chandra, *"PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning"*, *Computers & Security*, 2023, DOI: `10.1016/j.cose.2023.103545`.
- **Records**: 235,795 total (`0` = Phishing: 100,945; `1` = Legitimate: 134,850), 0 missing values.

### B. Message & Email Datasets (Part 2)
1. **UCI SMS Spam Collection** (Almeida & Hidalgo, 2011): `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip` — 5,572 messages (`ham` -> `0`: 4,825; `spam` -> `1`: 747).
2. **Phishing Email Dataset** (`zefang-liu/phishing-email-dataset`): `https://huggingface.co/datasets/zefang-liu/phishing-email-dataset` — 18,650 emails (`Safe Email` -> `0`: 11,322; `Phishing Email` -> `1`: 7,328).
- **Harmonized & Deduplicated Corpus**: 24,203 non-empty records reduced to **22,680 unique texts** (`0` = Legitimate/Ham: 15,494; `1` = Phishing/Spam: 7,186) before splitting.

## 5. Preprocessing Methodology
- **URL Pipeline**: `ml/url_features.py` extracts 19 URL-string-only features (`URLLength`, `DomainLength`, `IsDomainIP`, `TLD`, `TLDLength`, `NoOfSubDomain`, `HasObfuscation`, `NoOfObfuscatedChar`, `ObfuscationRatio`, `NoOfLettersInURL`, `LetterRatioInURL`, `NoOfDegitsInURL`, `DegitRatioInURL`, `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfAmpersandInURL`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`, `IsHTTPS`). Both training (`train_url_model.py`) and inference (`scorer.py`) invoke `extract_url_features` to prevent train/serve skew. Numeric features pass through; `TLD` uses `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`. Split via `GroupShuffleSplit` on `Domain` (189,074 train / 46,721 test).
- **Message Pipeline**: Exact normalized text deduplication prior to splitting; stratified 80/20 split by `(source, label)` (`StratifiedShuffleSplit`, `random_state=42`: 18,144 train / 4,536 test); `TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True, strip_accents="unicode")`.

## 6. URL ML Model Comparison
Evaluated on the domain-grouped 46,721-sample held-out test set:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.9971 | 0.9964 | 0.9986 | 0.9975 | 0.9991 | 0.0049 | 0.0014 |
| **LightGBM (Selected)** | **0.9973** | **0.9964** | **0.9988** | **0.9976** | **0.9992** | **0.0049** | **0.0012** |

## 7. Message Model Comparison
Evaluated on the 4,536-sample deduplicated stratified test set (`0`=legitimate, `1`=phishing/spam):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | FNR | Confusion Matrix (TN / FP / FN / TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.9751 | 0.9623 | 0.9589 | 0.9606 | 0.9953 | 0.0174 | 0.0411 | 3045 / 54 / 59 / 1378 |
| **Calibrated LinearSVC (Selected)** | **0.9780** | **0.9738** | **0.9562** | **0.9649** | **0.9960** | **0.0119** | **0.0438** | **3062 / 37 / 63 / 1374** |
| ComplementNB | 0.9583 | 0.9122 | 0.9610 | 0.9360 | 0.9921 | 0.0429 | 0.0390 | 2966 / 133 / 56 / 1381 |

`CalibratedClassifierCV(LinearSVC)` was selected for the highest F1-score (`0.9649`), highest ROC-AUC (`0.9960`), and lowest false-positive rate (`1.19%`).

## 8. Visual Detection Methodology
`ml/visual_analyzer.py` validates base64 PNG/JPEG images with Pillow (`Image.MAX_IMAGE_PIXELS = 25_000_000` decompression-bomb guard), runs local Tesseract OCR (`pytesseract`) on grayscale-preprocessed images, and evaluates extracted text for OTP theft, bank/KYC alerts, UPI/payment prompts, urgency, and brand-URL mismatch. Benign login pages without high-risk cues receive low risk (`<= 0.15`). When `GEMINI_API_KEY` and `GEMINI_MODEL` are configured, Gemini Vision (`0.60`) is combined with local OCR (`0.40`).

## 9. RAG Architecture
`rag/engine.py` ingests 5 verified public cybersecurity documents (`rag/verified_sources.json`), chunks them into 70 overlapping 140-word chunks with preserved metadata (`source_name`, `url`, `category`, `retrieval_date`, `chunk_id`), and indexes them via `TfidfVectorizer` + cosine similarity (`rag/index/rag_index.joblib`). Queries below `min_score=0.05` return no references and an explicit non-match status.

Verified sources indexed:
1. MITRE ATT&CK — T1566 Phishing (`https://attack.mitre.org/techniques/T1566/`)
2. MITRE ATT&CK — T1598 Phishing for Information (`https://attack.mitre.org/techniques/T1598/`)
3. RBI — Be(A)ware Booklet on Modus Operandi of Financial Frauds (`https://www.rbi.org.in/commonman/English/Scripts/Notification.aspx?Id=3299`)
4. OWASP Cheat Sheet Series — Multifactor Authentication (`https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/Multifactor_Authentication_Cheat_Sheet.md`)
5. UK NCSC — Phishing Attacks: Defending Your Organisation (`https://www.ncsc.gov.uk/guidance/phishing`)

## 10. Risk Fusion Methodology
- All valid agent risk scores are normalized to `[0.0, 1.0]`.
- Primary weights: `URL=0.45`, `Message=0.50`, `Link=0.25`, `Screenshot=0.60`.
- Embedded links (`"Link found in message"`) are aggregated (`0.80 * max + 0.20 * mean`) into a single link term to prevent double-counting.
- Missing agents (`risk is None`) are excluded; if all agents lack numeric risk, risk defaults to `0.50` (`suspicious`).
- Confirmed local SQLite feed match (`phishtank.status == "found"`) enforces `risk >= 0.92`.
- `trust_score = round((1 - risk) * 100)`; verdicts: `safe` (`>=75`), `suspicious` (`45–74`), `dangerous` (`<45`).
- Scores are explicitly labeled as heuristic indicators, not calibrated probabilities.

## 11. Evaluation Metrics
All model metrics reported in Sections 6 and 7 were measured on held-out test splits (`random_seed=42`) saved in `ml/reports/evaluation_report.json` and `ml/reports/message_evaluation_report.json`.

## 12. Test Results
- **Syntax Compilation**: `python -m py_compile main.py agents.py orchestrator.py` passed (exit code `0`).
- **Unit & Integration Tests**: `python -m unittest tests.test_url_ml tests.test_part2_e2e -v` — **52/52 tests passed** (`OK`, exit code `0`).
- **FastAPI Smoke Test** (`tests/smoke_test.py` via `TestClient`):
  - `GET /health` -> `200 OK`
  - `GET /` -> `200 OK`
  - `POST /analyze` (`url`, `https://www.google.com`) -> `safe`, `trust_score=100`, `risk_score=0.0007`, `rag_refs=3`
  - `POST /analyze` (`sms`, fake SBI KYC scam) -> `dangerous`, `trust_score=9`, `category=Fake Bank / KYC Alert`, `rag_refs=2`
  - `POST /analyze` (`email`, benign sync note) -> `safe`, `trust_score=96`
  - `POST /analyze` (`screenshot`, synthetic PayPal OTP/password prompt) -> `dangerous`, `trust_score=27`, `category=Credential Phishing`
  - `POST /analyze` (oversized >5 MB image) -> `413 Payload Too Large`

## 13. Limitations
- **Heuristic / Uncalibrated Scores**: Output scores are heuristic risk indicators rather than calibrated real-world probabilities.
- **Domain-Age / WHOIS Latency**: Live WHOIS lookups depend on external network availability and fail gracefully when offline.
- **OCR Sensitivity**: Local Tesseract OCR accuracy depends on screenshot resolution and font clarity; stylized or low-contrast images may yield sparse text when Gemini Vision is unconfigured.
- **Dataset Scope**: The message classifier is trained on English SMS spam and phishing emails; non-English or novel regional slang may rely more heavily on keyword indicators or Gemini.
- **Windows Environment**: SHAP native extensions remain blocked by Windows Application Control; permutation importance is used instead.

## 14. Security Considerations
- **No URL Visiting**: PhishGuard never opens, renders, or fetches submitted URLs.
- **Untrusted Input Isolation**: Message text and retrieved RAG snippets are wrapped in `<UNTRUSTED_MESSAGE>` / `<UNTRUSTED_REFERENCE_CONTEXT>` delimiters when passed to Gemini to mitigate prompt injection.
- **Upload & Size Guards**: `main.py` enforces MIME (`image/png`, `image/jpeg`), strict base64 validation, 5 MB payload limits, and Pillow pixel limits (`25M` pixels).
- **Credential Hygiene**: API keys are read strictly from environment variables (`GEMINI_API_KEY`, `GEMINI_MODEL`) and never hardcoded or logged.

## 15. Future Research Directions
- Probability calibration (e.g., isotonic/Platt scaling on a separate validation split) with Brier score and Expected Calibration Error (ECE) reporting.
- Multilingual transformer fine-tuning (e.g., XLM-RoBERTa / DistilBERT) for regional smishing detection.
- Automated periodic refresh of the RAG cybersecurity knowledge base and local phishing feed.
