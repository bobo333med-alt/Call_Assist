
CHAT-CORE GLOBAL — BUILD 1 (Liquid Glass UI + preserved web core)

WHAT THIS BUILD DOES
- Keeps the supplied Chat-Core Professional frontend and backend as its base.
- Adds a Liquid Glass visual layer without renaming/removing existing DOM IDs or event handlers.
- Keeps the existing login, friend/chat, call, translation, image/video/audio/file UI and API routes.
- Keeps the existing Render API URL and Firebase integration settings from the source project.

IMPORTANT ENGINEERING STATUS
This is a web build and a visual/compatibility milestone, NOT yet a finished worldwide production app.
The supplied browser app cannot directly embed RTranslator's Android-native offline engine. A native Android shell (Kotlin/Java + WebView bridge or a native port) is required.
Luna Translator is a separate Go/WebSocket relay and needs a real translation provider credential configured server-side. Demo mode is not real translation. This package does not fake either integration and does not include API secrets.

PRESERVED / EXISTING CAPABILITIES
- Firebase authentication and friend/chat flows present in source.
- WebRTC call/signaling flow present in source.
- Existing local/friends translation flows and audio transcription/TTS endpoints.
- Existing image, video/audio, and file attachment UI. Actual document extraction/translation depends on the existing backend path and supported parsers; acceptance of a file in the picker does not prove every format is extractable.

DEPLOYMENT
1. Keep a backup of your current deployed files.
2. Replace the frontend HTML only if you want the new visual layer; retain your current backend unless separately tested.
3. Backend dependencies and Render environment variables remain those in your existing deployment README. Never paste API keys into this HTML or a public GitHub repository.
4. Do not publish the supplied recommended Firestore rules blindly; validate them against your actual Firestore collections and participant schema.

VERIFICATION
- Python syntax compilation is performed on the included backend.
- HTML structure and JavaScript syntax checks should be run before deployment.
- Real Firebase login, two-device WebRTC, microphone routing/echo, uploads, transcription, TTS, and translation quality still require live-device testing.

NEXT REQUIRED INTEGRATION MILESTONES
A. Luna online engine: deploy the Luna Go relay as a separate service; keep provider keys server-side; add an authenticated WebSocket adapter in the FastAPI/backend or frontend. Verify reconnect, latency, language pairs, and billing limits.
B. RTranslator offline engine: create an Android app wrapper and native Kotlin service; evaluate the exact upstream version/models and device memory requirements; bridge start/stop/partial/final transcript events into Chat-Core. Preserve Apache-2.0 notices and upstream attribution.
C. Media pipeline: implement and test parsers for PDF, DOCX, XLSX, PPTX, TXT/CSV, plus OCR for scanned PDFs/images; video/audio extraction must be bounded by size, duration, and server limits.
D. Security: Firebase rules review, upload authorization, rate limiting, WebSocket auth, secrets management, TURN credential rotation, retention/deletion policy.

Do not call this build production-ready until the above integration and device acceptance tests pass.
