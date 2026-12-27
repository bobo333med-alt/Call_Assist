import ast
import unittest
from pathlib import Path


class MessengerAudioPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        helper = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "is_video_upload"
        )
        isolated = ast.Module(body=[helper], type_ignores=[])
        namespace = {}
        exec(compile(isolated, "main.py", "exec"), namespace)
        cls.is_video_upload = staticmethod(namespace["is_video_upload"])

    def test_messenger_audio_webm_is_not_misclassified_as_video(self):
        self.assertFalse(
            self.is_video_upload("friend-voice.webm", "audio/webm;codecs=opus", True)
        )

    def test_messenger_video_webm_remains_video(self):
        self.assertTrue(
            self.is_video_upload("clip.webm", "video/webm", True)
        )

    def test_messenger_mp4_with_generic_mime_remains_video(self):
        self.assertTrue(
            self.is_video_upload("clip.mp4", "application/octet-stream", True)
        )

    def test_face_to_face_detection_remains_legacy_compatible(self):
        self.assertTrue(
            self.is_video_upload("friend-voice.webm", "audio/webm;codecs=opus", False)
        )


if __name__ == "__main__":
    unittest.main()
