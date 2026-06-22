# ai-gateway

First microservice carved out of the Android app: proxies the Groq (medicine
scan, assistant chat, cancel-reason verification) and ElevenLabs (STT/TTS)
calls that used to be made directly from the APK with embedded API keys
(`GroqMedicineService.kt`, `AiChatService.kt`, `ElevenLabsVoiceService.kt`,
`CancelReasonAiVerifier.kt`). The app authenticates with its existing Firebase
ID token instead of an API key; this service holds the real provider keys.

## Run locally

```
pip install -r requirements.txt
export FIREBASE_SERVICE_ACCOUNT='<contents of the service-account JSON>'
export GROQ_API_KEY=gsk_xxxxx
export GROQ_AGENT_API_KEY=gsk_xxxxx
export ELEVENLABS_API_KEY=xi_xxxxx
export ELEVENLABS_VOICE_ID=xxxxx
uvicorn main:app --reload --port 8000
```

Get the service-account JSON from Firebase Console → Project Settings →
Service Accounts → Generate new private key, for the `where-is-my-medicine-it`
project (same one `supabase/functions/push-otp` uses).

## Deploy (Render)

1. Render → New → Blueprint → point at this repo, root directory
   `services/ai-gateway`.
2. Set the env vars listed in `render.yaml` (`sync: false` ones must be filled
   in manually in the Render dashboard — never commit them).
3. Note the deployed URL, e.g. `https://wimm-ai-gateway.onrender.com`.

## Roll out to the app

1. Add to `local.properties` (or the release signing config's equivalent):
   ```
   AI_GATEWAY_URL=https://wimm-ai-gateway.onrender.com
   ```
   Rebuild — `BuildConfig.AI_GATEWAY_URL` is what `AiGatewayClient.isConfigured()`
   checks.
2. The gateway path is otherwise **off by default**. Flip it on without a
   release by adding `ai_gateway_enabled: true` to the `flags` map in the
   `feature_flags/config` Firestore document (the same doc the admin
   dashboard's Settings → Feature Flags screen edits).
3. To roll back instantly, set `ai_gateway_enabled` back to `false` (or delete
   it) — `AiGatewayClient.shouldUse()` re-checks the flag on every call, no
   app update needed. The four call sites
   (`GroqMedicineService.analyseImage`, `AiChatService.chat`,
   `ElevenLabsVoiceService.speechToText`/`textToSpeech`,
   `CancelReasonAiVerifier.verify`) all fall back to calling Groq/ElevenLabs
   directly when the flag is off, so the embedded keys stay as a safety net
   until the gateway has proven itself in production.
4. Once confident, remove `GROQ_API_KEY`, `GROQ_AGENT_API_KEY`,
   `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID` from `local.properties` /
   release builds and delete the direct-call fallback branches in the four
   files above — at that point the keys only exist in this service.

## Next services (not built yet)

Following the same pattern (FastAPI + Firebase ID token auth + Render), in
order of planned rollout: `orders-service` (price validation, status
transitions, earnings/refund transactions currently done client-side in
`OrdersFirestoreRepository.kt`), `consultations-service` (bid validation,
approve/pay transitions in `ConsultationRepository.kt`), then promoting the
existing `supabase/functions/push-otp` into an `otp-service` here for
consistency.
