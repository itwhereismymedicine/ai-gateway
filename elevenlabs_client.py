"""Server-side port of ElevenLabsVoiceService.kt."""
from __future__ import annotations

import httpx

STT_ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"
TTS_ENDPOINT_PREFIX = "https://api.elevenlabs.io/v1/text-to-speech/"
STT_MODEL = "scribe_v1"
TTS_MODEL = "eleven_flash_v2_5"


class ElevenLabsError(Exception):
    pass


async def speech_to_text(api_key: str, audio_bytes: bytes, filename: str, language_code: str) -> str:
    files = {"file": (filename, audio_bytes, "audio/mp4")}
    data = {"model_id": STT_MODEL, "language_code": language_code}
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            STT_ENDPOINT,
            headers={"xi-api-key": api_key},
            data=data,
            files=files,
        )
    if resp.status_code != 200:
        raise ElevenLabsError(f"ElevenLabs STT error {resp.status_code}: {resp.text}")
    return resp.json().get("text", "").strip()


async def text_to_speech(api_key: str, voice_id: str, text: str) -> bytes:
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{TTS_ENDPOINT_PREFIX}{voice_id}",
            headers={"xi-api-key": api_key, "Accept": "audio/mpeg"},
            json={"text": text, "model_id": TTS_MODEL},
        )
    if resp.status_code != 200:
        raise ElevenLabsError(f"ElevenLabs TTS error {resp.status_code}: {resp.text}")
    return resp.content
