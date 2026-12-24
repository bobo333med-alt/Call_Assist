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

The bridge limits concurrent upstream sessions to two per worker, rejects
oversized or malformed audio frames, and requires a valid Firebase ID token.
Luna v3 supports Arabic (`ar`) as a **target** language but not as a source
language in the current API language matrix. The bridge enforces the published
source/target allowlists; Arabic-to-French/English must continue through another
engine until a provider supports Arabic source audio. For Messenger, the client checks `/health/luna` and uses this bridge for supported
language pairs when the server-side key is configured. Each recorded voice segment
is converted to PCM16 and streamed over the authenticated WebSocket. The source
transcript is obtained through the existing Messenger transcription route at the
same time Luna translates the segment, so the two provider waits run concurrently
rather than sequentially. If Luna fails, the already-obtained transcript is sent
to the existing Groq `/translate` route; the audio is not uploaded a second time.
Incoming translated voice continues to use Chat-Core's existing `/tts` playback
queue; Luna's binary TTS is disabled in this Messenger path to avoid duplicate
speech synthesis.

## Current integration boundary

This is segment-based streaming after the user finishes a voice segment; it is not
yet continuous live microphone interpretation while the user is speaking. A
separate AudioWorklet/PCM capture path is still required for true live streaming.
The client has not yet been verified with a live Luna provider session and two
signed-in devices. Do not claim live call translation is complete until those
tests pass. The bridge does not replace `/transcribe` or `/messenger/transcribe`.
