import asyncio
import datetime
import unittest
from unittest.mock import AsyncMock, patch

import jwt
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

import luna_realtime


class FirebaseTokenVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Chat-Core test")])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(cls.private_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .sign(cls.private_key, hashes.SHA256())
        )
        cls.certificate = cert.public_bytes(serialization.Encoding.PEM).decode("utf-8")
        cls.private_pem = cls.private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )

    def make_token(self, **overrides):
        now = int(datetime.datetime.now(datetime.timezone.utc).timestamp())
        claims = {
            "iss": "https://securetoken.google.com/chat-core-app",
            "aud": "chat-core-app",
            "sub": "test-user-123",
            "iat": now,
            "exp": now + 3600,
        }
        claims.update(overrides)
        return jwt.encode(
            claims,
            self.private_pem,
            algorithm="RS256",
            headers={"kid": "unit-test-kid"},
        )

    def test_accepts_valid_firebase_identity_token(self):
        token = self.make_token()
        with patch.object(
            luna_realtime,
            "_firebase_certificates",
            new=AsyncMock(return_value={"unit-test-kid": self.certificate}),
        ):
            uid = asyncio.run(luna_realtime._verify_firebase_id_token(token))
        self.assertEqual(uid, "test-user-123")

    def test_rejects_token_for_another_project(self):
        token = self.make_token(aud="another-project")
        with patch.object(
            luna_realtime,
            "_firebase_certificates",
            new=AsyncMock(return_value={"unit-test-kid": self.certificate}),
        ):
            with self.assertRaises(jwt.InvalidAudienceError):
                asyncio.run(luna_realtime._verify_firebase_id_token(token))

    def test_luna_language_matrix_matches_public_api(self):
        expected_sources = {"zh", "en", "ja", "ko", "pt", "de", "fr", "ru", "es", "it", "ms", "yue", "id", "th"}
        expected_targets = expected_sources | {"ar", "vi", "ur", "tr", "sw"}
        self.assertEqual(luna_realtime.SOURCE_LANGUAGES, expected_sources)
        self.assertEqual(luna_realtime.TARGET_LANGUAGES, expected_targets)
        self.assertNotIn("ar", luna_realtime.SOURCE_LANGUAGES)
        self.assertIn("ar", luna_realtime.TARGET_LANGUAGES)


    def test_authenticated_bridge_relays_pcm_and_translation_events(self):
        import json
        import os
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        class FakeUpstream:
            def __init__(self):
                self.queue = asyncio.Queue()
                self.sent = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def send(self, payload):
                self.sent.append(payload)
                if isinstance(payload, str):
                    command = json.loads(payload)
                    if command.get("action") == "start":
                        self.queue.put_nowait(json.dumps({"type": "session_opened", "request_id": "test-request"}))
                        self.queue.put_nowait(json.dumps({"type": "started"}))
                    elif command.get("action") == "finish":
                        self.queue.put_nowait(json.dumps({"type": "translation", "text": "Bonjour."}))
                        self.queue.put_nowait(json.dumps({"type": "completed"}))

            def __aiter__(self):
                return self

            async def __anext__(self):
                item = await self.queue.get()
                if item is None:
                    raise StopAsyncIteration
                return item

        fake = FakeUpstream()
        app = FastAPI()
        app.include_router(luna_realtime.router)
        with patch.dict(os.environ, {"VUILABS_API_KEY": "unit-test-key"}):
            with patch.object(
                luna_realtime,
                "_verify_firebase_id_token",
                new=AsyncMock(return_value="test-user"),
            ), patch.object(
                luna_realtime,
                "ws_connect",
                side_effect=lambda endpoint, **kwargs: fake,
            ) as connect:
                with TestClient(app) as client:
                    with client.websocket_connect("/ws/luna/interpret") as socket:
                        socket.send_json({"type": "auth", "token": "firebase-test-token"})
                        socket.send_json({
                            "type": "start",
                            "source_lang": "fr",
                            "target_lang": "ar",
                            "enable_tts": False,
                        })
                        self.assertEqual(socket.receive_json()["type"], "session_opened")
                        self.assertEqual(socket.receive_json()["type"], "started")
                        pcm = b"\\x00\\x00" * 1600
                        socket.send_bytes(pcm)
                        socket.send_json({"action": "finish"})
                        self.assertEqual(socket.receive_json()["text"], "Bonjour.")
                        self.assertEqual(socket.receive_json()["type"], "completed")

                connect.assert_called_once()
                self.assertEqual(connect.call_args.args[0], luna_realtime.LUNA_DEFAULT_URL)
                self.assertEqual(connect.call_args.kwargs["additional_headers"]["X-API-Key"], "unit-test-key")
                self.assertIn(pcm, fake.sent)
                start_payload = json.loads(next(item for item in fake.sent if isinstance(item, str)))
                self.assertEqual(start_payload["source_lang"], "fr")
                self.assertEqual(start_payload["target_lang"], "ar")
                self.assertFalse(start_payload["enable_tts"])

    def test_rejects_missing_token(self):
        with self.assertRaises(ValueError):
            asyncio.run(luna_realtime._verify_firebase_id_token(""))


if __name__ == "__main__":
    unittest.main()
