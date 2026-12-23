import ast
import unittest
from pathlib import Path


class LanguageCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        cls.names = None
        cls.whisper_codes = None
        cls.voices = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "LANG_NAMES":
                        cls.names = ast.literal_eval(node.value)
                    elif isinstance(target, ast.Name) and target.id == "WHISPER_LANG_CODES":
                        cls.whisper_codes = set(ast.literal_eval(node.value.args[0]))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "tts_endpoint":
                for child in ast.walk(node):
                    if isinstance(child, ast.Assign):
                        for target in child.targets:
                            if isinstance(target, ast.Name) and target.id == "voices":
                                cls.voices = ast.literal_eval(child.value)

    def test_all_21_ui_languages_are_available_for_translation(self):
        expected = {"ar", "fr", "en", "de", "tr", "it", "zh", "ru", "es", "pt",
                    "nl", "no", "ja", "ko", "ms", "yue", "id", "th", "vi", "ur", "sw"}
        self.assertEqual(set(self.names), expected)

    def test_whisper_receives_only_supported_language_hints(self):
        expected = set(self.names) - {"yue"}
        self.assertEqual(self.whisper_codes, expected)

    def test_every_language_has_a_tts_voice(self):
        self.assertEqual(set(self.voices), set(self.names))


if __name__ == "__main__":
    unittest.main()
