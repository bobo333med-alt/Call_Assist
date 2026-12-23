import ast
import unittest
from pathlib import Path


class LanguageCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        cls.assignments = {}
        cls.tts_voices = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "LANG_NAMES":
                        cls.assignments[target.id] = ast.literal_eval(node.value)
                    elif isinstance(target, ast.Name) and target.id == "WHISPER_LANG_CODES":
                        cls.assignments[target.id] = set(ast.literal_eval(node.value.args[0]))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "tts_endpoint":
                for child in ast.walk(node):
                    if isinstance(child, ast.Assign):
                        for target in child.targets:
                            if isinstance(target, ast.Name) and target.id == "voices":
                                cls.tts_voices = ast.literal_eval(child.value)

    def test_backend_translation_names_cover_every_chat_language(self):
        expected = {
            "ar", "fr", "en", "de", "tr", "it", "zh", "ru", "es", "pt",
            "nl", "no", "ja", "ko", "ms", "yue", "id", "th", "vi", "ur", "sw",
        }
        self.assertEqual(set(self.assignments["LANG_NAMES"]), expected)

    def test_speech_recognition_uses_only_supported_whisper_language_codes(self):
        expected = set(self.assignments["LANG_NAMES"]) - {"yue"}
        self.assertEqual(set(self.assignments["WHISPER_LANG_CODES"]), expected)
        self.assertNotIn("yue", self.assignments["WHISPER_LANG_CODES"])

    def test_tts_has_a_voice_for_every_chat_language(self):
        self.assertIsNotNone(self.tts_voices)
        self.assertEqual(set(self.tts_voices), set(self.assignments["LANG_NAMES"]))


if __name__ == "__main__":
    unittest.main()
