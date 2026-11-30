import base64
import binascii
import os
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from orchestrator import analyze

app = FastAPI(
    title="PhishGuard API",
    description="A prototype API for reviewing URLs, messages and webpage screenshots.",
    version="1.1.0",
)


class AnalysisRequest(BaseModel):
    type: Literal["url", "email", "sms", "screenshot"]
    content: str = Field(default="", max_length=12000)
    image_b64: Optional[str] = Field(default=None, max_length=7_000_000)
    image_mime: Optional[Literal["image/png", "image/jpeg"]] = None

    @field_validator("content")
    @classmethod
    def strip_content(cls, value: str) -> str:
        return value.strip()


@app.get("/health")
def health():
    return {"status": "ok", "service": "PhishGuard"}


@app.post("/analyze")
def run(req: AnalysisRequest):
    if req.type == "screenshot":
        if not req.image_b64:
            raise HTTPException(status_code=400, detail="A screenshot image is required.")
        if req.image_mime not in ("image/png", "image/jpeg"):
            raise HTTPException(status_code=400, detail="Only PNG and JPEG screenshots are supported.")
        try:
            image_bytes = base64.b64decode(req.image_b64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail="The screenshot data is not valid base64.")
        if len(image_bytes) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="The screenshot must be 5 MB or smaller.")
        if not image_bytes:
            raise HTTPException(status_code=400, detail="The screenshot is empty.")
    elif not req.content:
        raise HTTPException(status_code=400, detail="Content to analyse is required.")

    try:
        return analyze(req.type, req.content, req.image_b64, req.image_mime)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        print(f"Unhandled analysis error: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=500, detail="Analysis could not be completed due to an internal error.")


FRONT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
app.mount("/", StaticFiles(directory=FRONT, html=True), name="frontend")
