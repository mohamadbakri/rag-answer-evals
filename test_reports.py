import unittest

from evaluate import DATA, ROOT, read, score


class ScoringTests(unittest.TestCase):
    def test_recompute_saved_reports(self):
        for name in ("baseline", "strict", "examples"):
            with self.subTest(name=name):
                report = read(ROOT / "results" / (name + ".json"))
                predictions = [row["prediction"] for row in report["cases"]]
                result = score(read(DATA / "cases.json"), predictions)
                self.assertEqual(result["metrics"], report["metrics"])
                self.assertEqual(result["cases"], report["cases"])

    def test_incorrect_page_fails_even_when_number_matches(self):
        case = {"id": "rail", "answer": "48", "document": "travel.pdf", "page": 2}
        pred = {"id": "rail", "answer": "48", "citations": [{"document": "learning.pdf", "page": 2}]}
        row = score([case], [pred])["cases"][0]
        self.assertTrue(row["answer_ok"])
        self.assertFalse(row["passed"])

    def test_duplicate_id(self):
        predictions = read(ROOT / "examples" / "replay.json")
        with self.assertRaises(ValueError):
            score(read(DATA / "cases.json"), predictions + predictions[:1])
