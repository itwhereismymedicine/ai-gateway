"""
WHERE IS MY MEDICINE - AI gateway.

Proxies the third-party AI calls (Groq vision/chat, ElevenLabs STT/TTS) that
used to be made directly from the Android app with embedded API keys
(GroqMedicineService.kt, AiChatService.kt, ElevenLabsVoiceService.kt,
CancelReasonAiVerifier.kt). The app now sends its Firebase ID token instead
of an API key; this service holds the real provider keys.

Run dev:  uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import os

from fastapi import Depends, FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import Response
from pydantic import BaseModel

import elevenlabs_client
import groq_client
from auth import require_firebase_user

app = FastAPI(title="WHERE IS MY MEDICINE - AI Gateway", version="1.0.0")

GROQ_SCAN_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_AGENT_API_KEY = os.environ.get("GROQ_AGENT_API_KEY", "")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "")


@app.get("/api/health")
def health():
    return {"status": "ok", "app": "ai-gateway"}


# ---------------------------------------------------------------------------
# Medicine scan (GroqMedicineService.kt)
# ---------------------------------------------------------------------------
class MedicineScanRequest(BaseModel):
    image_data_url: str  # "data:image/jpeg;base64,...", resized/encoded client-side


@app.post("/api/v1/medicine-scan")
async def medicine_scan(body: MedicineScanRequest, uid: str = Depends(require_firebase_user)):
    if not GROQ_SCAN_API_KEY:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY not configured")
    try:
        medications = await groq_client.analyse_image(GROQ_SCAN_API_KEY, body.image_data_url)
    except groq_client.GroqError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"medications": medications}


# ---------------------------------------------------------------------------
# Assistant chat (AiChatService.kt)
# ---------------------------------------------------------------------------
class ChatMessageIn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    history: list[ChatMessageIn]
    language_code: str = "en"


@app.post("/api/v1/chat")
async def chat(body: ChatRequest, uid: str = Depends(require_firebase_user)):
    if not GROQ_AGENT_API_KEY:
        raise HTTPException(status_code=503, detail="GROQ_AGENT_API_KEY not configured")
    try:
        reply = await groq_client.chat(
            GROQ_AGENT_API_KEY,
            [m.model_dump() for m in body.history],
            body.language_code,
        )
    except groq_client.GroqError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    # Raw reply, [ESCALATE]/[ACTIONS] markers included — the app parses/strips
    # them itself (AiChatService.parseActions / stripActions).
    return {"reply": reply}


# ---------------------------------------------------------------------------
# Cancellation reason verification (CancelReasonAiVerifier.kt)
# ---------------------------------------------------------------------------
class CancelVerifyRequest(BaseModel):
    reason: str


@app.post("/api/v1/cancel-reason-verify")
async def cancel_reason_verify(body: CancelVerifyRequest, uid: str = Depends(require_firebase_user)):
    if not GROQ_SCAN_API_KEY:
        # Same fail-open behavior as the Kotlin client: don't block cancellation.
        return {"valid": True, "message": None}
    message = await groq_client.verify_cancel_reason(GROQ_SCAN_API_KEY, body.reason)
    return {"valid": message is None, "message": message}


# ---------------------------------------------------------------------------
# Voice (ElevenLabsVoiceService.kt)
# ---------------------------------------------------------------------------
@app.post("/api/v1/stt")
async def speech_to_text(
    file: UploadFile = File(...),
    language_code: str = Form("en"),
    uid: str = Depends(require_firebase_user),
):
    if not ELEVENLABS_API_KEY:
        raise HTTPException(status_code=503, detail="ELEVENLABS_API_KEY not configured")
    audio_bytes = await file.read()
    try:
        text = await elevenlabs_client.speech_to_text(
            ELEVENLABS_API_KEY, audio_bytes, file.filename or "audio.m4a", language_code
        )
    except elevenlabs_client.ElevenLabsError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"text": text}


class TtsRequest(BaseModel):
    text: str


@app.post("/api/v1/tts")
async def text_to_speech(body: TtsRequest, uid: str = Depends(require_firebase_user)):
    if not ELEVENLABS_API_KEY or not ELEVENLABS_VOICE_ID:
        raise HTTPException(status_code=503, detail="ElevenLabs not configured")
    try:
        audio = await elevenlabs_client.text_to_speech(ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID, body.text)
    except elevenlabs_client.ElevenLabsError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(content=audio, media_type="audio/mpeg")
