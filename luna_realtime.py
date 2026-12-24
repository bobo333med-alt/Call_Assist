"""Authenticated server-side bridge to the Luna interpretation v3 API.

The Firebase ID token is supplied as the first WebSocket message. Provider
credentials remain on the server and are never sent to the browser.
"""
import asyncio
import json
import os
import re
import time
from typing import Any

import httpx
import jwt
from cryptography import x509
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

router = APIRouter()
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "chat-core-app")
FIREBASE_CERTS_URL = (
    "https://www.googleapis.com/robot/v1/metadata/x509/"
    "securetoken@system.gserviceaccount.com"
)
LUNA_DEFAULT_URL = "wss://api.vuilabs.ai/v1/interpret/stream"
SOURCE_LANGUAGES = frozenset({"zh", "en", "ja", "ko", "pt", "de", "fr", "ru", "es", "it", "ms", "yue", "id", "th"})
TARGET_LANGUAGES = frozenset({"zh", "en", "ja", "ko", "pt", "de", "fr", "ru", "es", "it", "ms", "yue", "id", "th", "ar", "vi", "ur", "tr", "sw"})
MAX_PCM_FRAME_BYTES = 32_000  # 1 second of 16 kHz mono PCM16
CERT_CACHE: dict[str, Any] = {"expires": 0.0, "certs": {}}
LUNA_SLOTS = asyncio.Semaphore(2)


async def _firebase_certificates() -> dict[str, str]:
    now = time.time()
    if CERT_CACHE["expires"] > now and CERT_CACHE["certs"]:
        return CERT_CACHE["certs"]

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(FIREBASE_CERTS_URL)
        response.raise_for_status()
        certs = response.json()

    cache_control = response.headers.get("cache-control", "")
    match = re.search(r"max-age=(\d+)", cache_control)
    max_age = int(match.group(1)) if match else 1800
    CERT_CACHE["certs"] = certs
    CERT_CACHE["expires"] = now + min(max_age, 21_600)
    return certs


async def _verify_firebase_id_token(token: str) -> str:
    if not token or len(token) > 12_000:
        raise ValueError("Missing or invalid Firebase sign-in token")

    header = jwt.get_unverified_header(token)
    if header.get("alg") != "RS256" or not header.get("kid"):
        raise ValueError("Unsupported Firebase token")

    certs = await _firebase_certificates()
    certificate = certs.get(header["kid"])
    if not certificate:
        CERT_CACHE["expires"] = 0
        certs = await _firebase_certificates()
        certificate = certs.get(header["kid"])
    if not certificate:
        raise ValueError("Firebase signing certificate not found")

    public_key = x509.load_pem_x509_certificate(certificate.encode("utf-8")).public_key()
    claims = jwt.decode(
        token,
        public_key,
        algorithms=["RS256"],
        audience=FIREBASE_PROJECT_ID,
        issuer=f"https://securetoken.google.com/{FIREBASE_PROJECT_ID}",
        options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        leeway=30,
    )
    uid = claims.get("sub", "")
    if not isinstance(uid, str) or not uid or len(uid) > 128:
        raise ValueError("Invalid Firebase user")
    return uid


@router.websocket("/ws/luna/interpret")
async def luna_interpret(websocket: WebSocket) -> None:
    """Relay authenticated 16 kHz PCM16 frames to Luna v3 and stream results."""
    await websocket.accept()
    try:
        auth = await websocket.receive_json()
        if not isinstance(auth, dict) or auth.get("type") != "auth":
            await websocket.close(code=4401, reason="Firebase authentication required")
            return
        try:
            uid = await _verify_firebase_id_token(str(auth.get("token", "")))
        except Exception:
            await websocket.close(code=4401, reason="Firebase authentication failed")
            return

        start = await websocket.receive_json()
        if not isinstance(start, dict) or start.get("type") != "start":
            await websocket.close(code=4400, reason="A start message is required")
            return

        source = str(start.get("source_lang", "")).strip()
        target = str(start.get("target_lang", "")).strip()
        if source not in SOURCE_LANGUAGES or target not in TARGET_LANGUAGES:
            await websocket.close(code=4400, reason="Luna v3 does not support this source/target language pair")
            return
        if source == target:
            await websocket.close(code=4400, reason="Source and target languages must differ")
            return

        api_key = os.getenv("VUILABS_API_KEY", "").strip()
        if not api_key:
            await websocket.close(code=1011, reason="Luna provider is not configured")
            return

        endpoint = os.getenv("VUILABS_WS_URL", LUNA_DEFAULT_URL).strip()
        if not endpoint.startswith("wss://"):
            await websocket.close(code=1011, reason="Luna endpoint must use secure WebSocket")
            return

        enable_tts = bool(start.get("enable_tts", True))
        start_payload = {
            "action": "start",
            "source_lang": source,
            "target_lang": target,
            "enable_tts": enable_tts,
            "enable_vad": False,
        }
        if enable_tts:
            # Clone mode uses the incoming speaker audio and avoids assuming
            # that a preset voice ID exists for every target language.
            start_payload.update({
                "tts_backend": "lunasi-tts",
                "voice_mode": "clone",
            })

        async with LUNA_SLOTS:
            async with ws_connect(
                endpoint,
                additional_headers={"X-API-Key": api_key},
                open_timeout=15,
                ping_interval=20,
                max_size=4 * 1024 * 1024,
            ) as upstream:
                await upstream.send(json.dumps(start_payload))
                upstream_finished = asyncio.Event()

                async def send_audio_and_controls() -> None:
                    try:
                        while True:
                            message = await websocket.receive()
                            if message["type"] == "websocket.disconnect":
                                return
                            raw_audio = message.get("bytes")
                            if raw_audio is not None:
                                if not raw_audio or len(raw_audio) > MAX_PCM_FRAME_BYTES or len(raw_audio) % 2:
                                    await websocket.close(code=4400, reason="Audio must be PCM16 frames up to one second")
                                    return
                                await upstream.send(raw_audio)
                                continue

                            raw_text = message.get("text")
                            if raw_text is None:
                                continue
                            try:
                                control = json.loads(raw_text)
                            except json.JSONDecodeError:
                                await websocket.close(code=4400, reason="Invalid control message")
                                return
                            action = control.get("action") if isinstance(control, dict) else None
                            if action == "finish":
                                await upstream.send(json.dumps({"action": "finish"}))
                                await upstream_finished.wait()
                                return
                            if action == "cancel":
                                return
                            await websocket.close(code=4400, reason="Unsupported control action")
                            return
                    except WebSocketDisconnect:
                        return

                async def receive_luna_events() -> None:
                    try:
                        async for event in upstream:
                            if isinstance(event, bytes):
                                await websocket.send_bytes(event)
                            else:
                                await websocket.send_text(event)
                                try:
                                    parsed = json.loads(event)
                                except (TypeError, json.JSONDecodeError):
                                    parsed = {}
                                if parsed.get("type") in ("completed", "error"):
                                    return
                    finally:
                        upstream_finished.set()

                incoming = asyncio.create_task(send_audio_and_controls())
                outgoing = asyncio.create_task(receive_luna_events())
                done, pending = await asyncio.wait(
                    (incoming, outgoing), return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    exception = task.exception()
                    if exception:
                        raise exception

    except WebSocketDisconnect:
        return
    except ConnectionClosed:
        try:
            await websocket.close(code=1011, reason="Luna stream closed")
        except Exception:
            pass
    except Exception:
        # Never forward provider exception text: it may contain request metadata.
        try:
            await websocket.close(code=1011, reason="Luna interpretation unavailable")
        except Exception:
            pass


@router.get("/health/luna")
async def luna_health() -> dict[str, Any]:
    """Expose readiness metadata only; never return the provider credential."""
    return {
        "configured": bool(os.getenv("VUILABS_API_KEY", "").strip()),
        "source_languages": sorted(SOURCE_LANGUAGES),
        "target_languages": sorted(TARGET_LANGUAGES),
    }
