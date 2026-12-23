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

    def test_luna_language_matrix_keeps_arabic_target_only(self):
        self.assertIn("fr", luna_realtime.SOURCE_LANGUAGES)
        self.assertIn("fr", luna_realtime.TARGET_LANGUAGES)
        self.assertNotIn("ar", luna_realtime.SOURCE_LANGUAGES)
        self.assertIn("ar", luna_realtime.TARGET_LANGUAGES)

    def test_rejects_missing_token(self):
        with self.assertRaises(ValueError):
            asyncio.run(luna_realtime._verify_firebase_id_token(""))


if __name__ == "__main__":
    unittest.main()
