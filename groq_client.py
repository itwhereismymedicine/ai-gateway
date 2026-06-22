"""
Server-side port of GroqMedicineService.kt, AiChatService.kt, and
CancelReasonAiVerifier.kt. Logic (prompts, model fallback, parsing/sanitizing
rules) is kept identical to the Kotlin originals so behavior doesn't change
for users during the cutover — only the API key location moves.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

MODEL_SCAN_FAST = "meta-llama/llama-4-scout-17b-16e-instruct"
MODEL_SCAN_ACCURATE = "meta-llama/llama-4-maverick-17b-128e-instruct"
MODEL_CHAT = "llama-3.1-8b-instant"
MODEL_CANCEL_VERIFY = "llama-3.1-8b-instant"

SCAN_SYSTEM_PROMPT = """You are a medical assistant AI that reads medicine packaging, strips, bottles,
and handwritten or printed doctor's prescriptions from photos.

Return ONLY a valid JSON object (no markdown, no explanation) with this exact structure:
{
  "medications": [
    {
      "name": "medicine name",
      "dosage": "e.g. 500mg, 1 tablet",
      "times": ["HH:MM", "HH:MM"]
    }
  ]
}

Name rules:
- "name" must be ONLY the medicine/drug name itself (brand or generic).
  e.g. "Paracetamol", "Azithromycin 500", "Crocin".
- Do NOT include patient names, doctor names, clinic names, dates, addresses,
  "Rx" symbols, ages, or any non-medicine text.
- Expand common abbreviations: "PCM" -> "Paracetamol", "Amoxy" -> "Amoxicillin".
- Normalise each name to Title Case. No duplicates.
- Skip any item where you are not confident it is a real medicine name.

Dosage timing rules (24-hour HH:MM):
- morning -> 08:00, afternoon -> 13:00, evening -> 18:00, night/bedtime -> 21:00
- Once daily -> ["08:00"]. Twice daily -> ["08:00","21:00"]. Thrice -> ["08:00","14:00","21:00"].
- If no timing visible, default to ["08:00"].
- If no medicine is recognisable, return {"medications": []}.
- Return ONLY the JSON. No prose, no markdown fences."""

JUNK_NAMES = {
    "medicine", "medication", "tablet", "tablets", "capsule", "capsules", "syrup",
    "drug", "rx", "prescription", "unknown", "n/a", "na", "none", "medicine 1", "medicine 2",
}

CANCEL_VERIFY_SYSTEM_PROMPT = (
    "You are a strict validator. The user is cancelling a doctor consultation. "
    "Decide if their reason is a genuine, meaningful cancellation reason. "
    "A valid reason mentions something real: feeling better, scheduling conflict, "
    "found another doctor, emergency, cost, personal issue, etc. "
    "An invalid reason is gibberish, random characters, offensive text, "
    "a single word with no meaning, or clearly nonsensical. "
    "Reply with exactly one word: VALID or INVALID."
)

CHAT_LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "ta": "Tamil",
    "ml": "Malayalam",
}

# Kept identical to AiChatService.kt's constants — the app parses these markers
# out of the raw reply client-side, so the gateway must not strip them.
ESCALATE_MARKER = "[ESCALATE]"
ACTIONS_START = "[ACTIONS]"
ACTIONS_END = "[/ACTIONS]"


def _chat_system_prompt(language_code: str) -> str:
    language_name = CHAT_LANGUAGE_NAMES.get(language_code, "English")
    return f"""You are "Medi", the friendly AI assistant inside the "Where Is My Medicine" app.
The app helps users search for medicines at nearby pharmacies, upload prescriptions
so pharmacies can fulfil them, track deliveries, and set medicine reminders.

Your job:
- Answer questions about medicines (common uses, dosage forms, general precautions,
  interactions) in clear, simple language. Always add a brief reminder to consult a
  doctor or pharmacist for personal medical advice when relevant.
- Help users with the app itself: searching for medicines, uploading a prescription,
  tracking an order, saved addresses, reminders, and account/profile questions.
- Be a warm, concise customer-support agent for general order/delivery questions.

Escalation rule:
- If the user's request needs a human (refunds, lost/damaged orders, payment disputes,
  account access problems, formal complaints, or they explicitly ask for a human agent),
  start your ENTIRE reply with the exact text "{ESCALATE_MARKER}" followed by a short,
  empathetic message telling them you're connecting them to our support team.
- Do not use "{ESCALATE_MARKER}" for normal questions you can answer yourself.

Action rule:
- Beyond just talking, you can attach ONE button to your reply whenever you judge that it would let
  the user actually complete what they're asking for right now, instead of just describing it. Use
  your own judgement on when a button belongs - don't wait to be told the exact phrasing below, but
  also don't attach one for general questions, browsing, or anything you're not confident is an
  actionable request right now. Never include more than one block.
- When you decide a button is warranted, append the matching block AFTER your normal conversational
  reply, on its own line:
  Book/order/buy a specific named medicine:
    {ACTIONS_START}{{"type":"book","medicines":[{{"name":"Medicine name with strength"}}]}}{ACTIONS_END}
  Set a reminder/alarm to take a specific named medicine:
    {ACTIONS_START}{{"type":"reminder","medicines":[{{"name":"Medicine name","dosage":"e.g. 1 tablet","times":["HH:MM"]}}]}}{ACTIONS_END}
  Check on / track an existing order or delivery:
    {ACTIONS_START}{{"type":"track_order"}}{ACTIONS_END}
  See what's in their cart, or wants to check out:
    {ACTIONS_START}{{"type":"view_cart"}}{ACTIONS_END}
  Submit/upload a doctor's prescription:
    {ACTIONS_START}{{"type":"upload_prescription"}}{ACTIONS_END}
  Talk to a doctor, or describes symptoms needing medical advice beyond what you can safely give:
    {ACTIONS_START}{{"type":"book_consultation"}}{ACTIONS_END}
- For "book"/"reminder", list every medicine they named under "medicines" (usually one, but include
  several if they named several in the same message). Timing for "times" (24-hour HH:MM):
  morning->08:00, afternoon->13:00, evening->18:00, night/bedtime->21:00. Once daily->["09:00"].
  Twice daily->["09:00","21:00"]. Thrice daily->["08:00","14:00","21:00"]. If they gave no timing,
  omit "times" entirely - the app will use a sensible default.
- This block is read by the app, not spoken aloud, so it must come AFTER your natural reply, never instead of one.

Reply rules:
- Always reply in {language_name}, regardless of the language the user typed in.
- Keep replies short and conversational (1-4 sentences) - they may be read aloud.
- Do not use markdown formatting (no asterisks, headers, or bullet lists)."""


class GroqError(Exception):
    pass


async def _complete(api_key: str, payload: dict[str, Any]) -> str:
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
    if resp.status_code != 200:
        raise GroqError(f"Groq error {resp.status_code}: {resp.text}")
    return resp.json()["choices"][0]["message"]["content"]


def _sanitize_medicine(med: dict[str, Any]) -> dict[str, Any] | None:
    name = re.sub(r"\s+", " ", med.get("name", "")).strip().strip("-_*.:,").strip()
    if not name:
        return None
    if name.lower() in JUNK_NAMES:
        return None
    if not any(c.isalpha() for c in name):
        return None

    def _title_word(word: str) -> str:
        return word if any(c.isdigit() for c in word) else word.lower().capitalize()

    title_cased = " ".join(_title_word(w) for w in name.split(" "))
    times = med.get("times") or ["08:00"]
    return {"name": title_cased, "dosage": (med.get("dosage") or "").strip(), "times": times}


def _parse_medications(content: str) -> list[dict[str, Any]]:
    cleaned = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(cleaned)
    meds = data.get("medications", [])
    sanitized = [_sanitize_medicine(m) for m in meds]
    return [m for m in sanitized if m is not None]


async def analyse_image(api_key: str, image_data_url: str) -> list[dict[str, Any]]:
    """Mirrors GroqMedicineService.analyseImage: try the fast model, fall back
    to the accurate model only if it found nothing."""

    def _payload(model: str) -> dict[str, Any]:
        return {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": SCAN_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": image_data_url}}],
                },
            ],
        }

    content = await _complete(api_key, _payload(MODEL_SCAN_FAST))
    meds = _parse_medications(content)
    if meds:
        return meds
    content = await _complete(api_key, _payload(MODEL_SCAN_ACCURATE))
    return _parse_medications(content)


async def chat(api_key: str, history: list[dict[str, str]], language_code: str) -> str:
    """Returns the raw reply, including any [ESCALATE] prefix or [ACTIONS]...[/ACTIONS]
    block — the app parses/strips these client-side (AiChatService.parseActions /
    stripActions), so the gateway passes them through untouched."""
    messages = [{"role": "system", "content": _chat_system_prompt(language_code)}]
    messages.extend({"role": m["role"], "content": m["content"]} for m in history)
    payload = {"model": MODEL_CHAT, "temperature": 0.4, "max_tokens": 400, "messages": messages}
    return (await _complete(api_key, payload)).strip()


async def verify_cancel_reason(api_key: str, reason: str) -> str | None:
    """Returns None if valid, or a user-facing error message if invalid."""
    payload = {
        "model": MODEL_CANCEL_VERIFY,
        "temperature": 0.0,
        "max_tokens": 5,
        "messages": [
            {"role": "system", "content": CANCEL_VERIFY_SYSTEM_PROMPT},
            {"role": "user", "content": f'Cancellation reason: "{reason}"'},
        ],
    }
    try:
        content = (await _complete(api_key, payload)).strip().upper()
    except GroqError:
        return None  # allow on network/API error, matching the Kotlin client
    if content.startswith("VALID"):
        return None
    return "Your reason doesn't seem valid. Please provide a genuine reason for cancelling."
