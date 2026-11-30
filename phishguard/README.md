# PhishGuard — prototype v1.1

PhishGuard is a prototype that reviews website links, email, SMS and webpage screenshots for common phishing signals. It returns a heuristic trust indicator, evidence from the analysis modules, an explanation and practical recommendations.

## What changed in this revision

- Reworked the interface with a restrained, responsive product design.
- Added clearer input labels, examples, upload validation and safer result rendering.
- Added request validation and screenshot MIME/size checks.
- Removed permissive cross-origin access because the frontend and API are served from the same application.
- Added `/health` for a simple backend check.
- Fixed timezone-aware WHOIS date subtraction.
- Ensured unsupported or empty input types cannot silently receive a safe verdict.
- Clarified that the score is a heuristic indicator, not a probability.
- Kept optional Claude analysis with a rule-based fallback.

## Run on Windows PowerShell

Open a terminal in this `phishguard` folder:

```powershell
cd backend
python -m venv venv
```

If PowerShell blocks activation, do not activate the environment. Call its Python executable directly:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m uvicorn main:app --reload
```

Open:

- App: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

If Windows Application Control blocks Python or package installation, ask the device administrator to approve the required executable. Do not bypass a managed-device security policy.

## Optional Claude analysis

Without an API key and a supported model ID, URL and message checks use local heuristics. Screenshot review is marked as not assessed. To enable optional Claude analysis, set both values in the same PowerShell terminal before starting Uvicorn:

```powershell
$env:ANTHROPIC_API_KEY="your-api-key"
$env:CLAUDE_MODEL="your-supported-model-id"
.\venv\Scripts\python.exe -m uvicorn main:app --reload
```

Use a model ID currently supported by your Anthropic account. Do not commit API keys to GitHub or share them in screenshots.

## Important limitations

- This is a prototype, not a production security product.
- It does not currently connect to PhishTank or Google Safe Browsing.
- It does not currently use LangGraph, LightGBM, XGBoost, Hugging Face Transformers, OpenCV or SHAP.
- URL and message heuristics can produce false positives and false negatives.
- WHOIS lookups depend on external availability and can be slow.
- Screenshot analysis requires a configured vision-capable Claude model; otherwise the module reports that it did not assess the image.
- The trust indicator is not calibrated against a labelled dataset and must not be described as a probability.
- No user submissions are intentionally persisted by this prototype.

## Suggested evaluation before a hackathon demo

Create a labelled holdout set with legitimate and phishing URLs/messages. Report precision, recall, F1-score, false-positive rate and average response time. Compare against a simple baseline and document the dataset source and limitations.
