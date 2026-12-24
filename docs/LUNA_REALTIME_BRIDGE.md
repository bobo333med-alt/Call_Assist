# Luna v3 real-time bridge

Chat-Core now exposes an authenticated server-side WebSocket bridge at
`/ws/luna/interpret`. It connects to VUI Labs' global v3 endpoint by default.
The provider key is read only from the server-side `VUILABS_API_KEY` environment
variable; it is never returned to the browser or written to logs.

## Browser protocol

1. The signed-in Firebase client opens a WebSocket to
   `wss://<chat-core-host>/ws/luna/interpret`.
2. First text frame:
   ```json
   {"type":"auth","token":"<Firebase ID token>"}
   ```
   The server verifies the token signature, issuer, audience, expiry and subject
   against Firebase project `chat-core-app`.
3. Second text frame:
   ```json
   {"type":"start","source_lang":"en","target_lang":"ar","enable_tts":true}
   ```
4. Send binary frames containing mono 16 kHz PCM16 little-endian audio. Each
   frame must be even-length and no larger than 32,000 bytes (one second).
5. Send the text frame `{"action":"finish"}` when the utterance/session ends.
6. The server starts Luna v3 in speaker-clone TTS mode (no preset voice ID is assumed), relays Luna text events unchanged and relays binary speech frames
   unchanged. A speech metadata JSON event is followed by its binary float32
   audio frame, as defined by Luna v3. The client must preserve this ordering.

## Server configuration

- `VUILABS_API_KEY`: required secret; configure it only in the server's secret
  manager. Do not commit it or put it in browser code.
- `VUILABS_WS_URL`: optional secure WebSocket URL override. Defaults to
  `wss://api.vuilabs.ai/v1/interpret/stream`.
- `FIREBASE_PROJECT_ID`: optional; defaults to `chat-core-app`.

The bridge limits concurrent upstream sessions to three per worker, rejects
oversized or malformed audio frames, and requires a valid Firebase ID token.
Luna v3 supports Arabic (`ar`) as a **target** language but not as a source
language in the current API language matrix. The bridge enforces the published
source/target allowlists; Arabic-to-French/English must continue through another
engine until a provider supports Arabic source audio. For Messenger, the client now checks `/health/luna` and uses this bridge for
supported language pairs when the server-side key is configured. It separately
uses the existing Messenger transcription route to retain the original source
transcript, then stores Luna's translated text through the existing chat flow.
Incoming translated voice continues to use Chat-Core's existing `/tts` playback
queue; the Luna binary TTS stream is disabled in this Messenger path to avoid
paying for a second speech synthesis output. The bridge is not a replacement
for the existing `/transcribe` and `/messenger/transcribe` routes.

## Current integration boundary

This commit adds the authenticated provider transport. The current Chat-Core
frontend still uses its existing Messenger segment transcription flow; a
separate UI/audio-capture change is required to stream PCM16 frames to this
WebSocket and play the returned translated audio. Do not label Messenger as
Luna-powered until that client path is implemented and tested with a live
provider session and two signed-in devices.
