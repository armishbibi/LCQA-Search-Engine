import unittest
from src.preprocessing import clean_text, transform_record


class TestPreprocessing(unittest.TestCase):
    def test_clean_text_removes_prefixes_and_artifacts(self):
        raw = "  Q:   What is   Zakat ( ) in Islam?  \n"
        self.assertEqual(clean_text(raw, strip_prefix=r"(?:Q|Question)"), "What is Zakat in Islam?")

    def test_transform_valid_record(self):
        raw = {
            "Question": "Q: What is Zakat?",
            "Answer": "A: Zakat is an obligatory charity ( ).",
            "document": "Quran and Hadith supporting text here.",
        }
        doc = transform_record(raw, doc_id=1)
        self.assertIsNotNone(doc)
        self.assertEqual(doc["doc_id"], 1)
        self.assertEqual(doc["title"], "What is Zakat?")
        self.assertEqual(doc["content"], "Zakat is an obligatory charity .")
        self.assertEqual(doc["metadata"]["answer_length"], 6)
        self.assertEqual(doc["metadata"]["context_length"], 6)

    def test_transform_drops_missing_fields(self):
        self.assertIsNone(transform_record({"Question": "Q: Test?", "Answer": "", "document": "Text"}, 1))
        self.assertIsNone(transform_record({"Question": "Q: Test?", "Answer": "Ans", "document": "   "}, 1))
        self.assertIsNone(transform_record({"Question": None, "Answer": "Ans", "document": "Text"}, 1))


if __name__ == "__main__":
    unittest.main()
