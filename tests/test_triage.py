import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import triage


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = triage.Classifier(triage.read_csv(
            triage.FIXTURES / "train.csv", ("label", "text")
        ))

    def test_heldout_set(self):
        results = triage.evaluate(self.model, triage.read_csv(
            triage.FIXTURES / "heldout.csv", ("label", "text")
        ))
        self.assertEqual(results, {
            "fixture": "held-out synthetic", "examples": 9, "correct": 9,
            "incorrect": 0, "abstained": 0,
        })

    def test_heldout_text_is_not_in_training(self):
        def examples(name):
            return {text for _, text in triage.read_csv(
                triage.FIXTURES / name, ("label", "text")
            )}
        self.assertTrue(examples("heldout.csv").isdisjoint(examples("train.csv")))

    def test_words_learned_from_provided_training(self):
        rows = [(label, phrase) for label, phrase in (
            ("access", "apple apricot"),
            ("connectivity", "banana blueberry"),
            ("software", "cherry clementine"),
        ) for _ in range(2)]
        self.assertEqual(triage.Classifier(rows).classify("apple apricot")[0], "access")
        rows = [("software" if label == "access" else "access" if label == "software" else label, text)
                for label, text in rows]
        self.assertEqual(triage.Classifier(rows).classify("apple apricot")[0], "software")

    def test_insufficient_training_is_rejected(self):
        with self.assertRaises(triage.BadInput):
            triage.Classifier([("access", "account password")])

    def test_ambiguous_gets_no_draft(self):
        entry = triage.triage(self.model, [("SYN-099", "password wifi")])["queue"][0]
        self.assertEqual(entry["status"], "review_no_draft")
        self.assertIsNone(entry["draft"])
        self.assertIn("ambiguous", entry["reason"])

    def test_unknown_vocabulary_gets_no_draft(self):
        entry = triage.triage(self.model, [("SYN-099", "penguin tulip")])["queue"][0]
        self.assertEqual(entry["status"], "review_no_draft")
        self.assertIsNone(entry["model_score"])

    def test_identical_duplicate_appears_once(self):
        result = triage.triage(self.model, [("SYN-099", "account password")] * 2)
        self.assertEqual(result["duplicate_rows"], 1)
        self.assertEqual(len(result["queue"]), 1)

    def test_conflicting_duplicate_is_rejected(self):
        with self.assertRaisesRegex(triage.BadInput, "conflicting duplicate"):
            triage.triage(self.model, [
                ("SYN-099", "account password"), ("SYN-099", "wifi network")
            ])

    def test_invalid_synthetic_id_is_rejected(self):
        with self.assertRaisesRegex(triage.BadInput, "synthetic ID"):
            triage.triage(self.model, [("ordinary-id", "account password")])


class CliTests(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, str(triage.ROOT / "triage.py"), *args],
            capture_output=True, text=True, check=False,
        )

    def custom(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.csv"
            path.write_bytes(data)
            return self.invoke("triage", str(path))

    def test_demo(self):
        proc = self.invoke("demo")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        queue = json.loads(proc.stdout)
        self.assertEqual(queue["duplicate_rows"], 1)
        self.assertEqual([row["status"] for row in queue["queue"]], [
            "review_draft", "review_draft", "review_draft", "review_no_draft", "review_no_draft"
        ])
        self.assertEqual([row["category"] for row in queue["queue"][:3]],
                         ["access", "connectivity", "software"])

    def test_custom_csv_never_echoes_input(self):
        data = io.StringIO()
        csv.writer(data).writerows([
            ["id", "text"], ["SYN-051", "account password is rejected, identifier PLUM_FIELD"]
        ])
        proc = self.custom(data.getvalue().encode())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["queue"][0]["status"], "review_draft")
        self.assertNotIn("PLUM_FIELD", proc.stdout + proc.stderr)

    def test_conflict_fails_without_partial_queue(self):
        proc = self.custom(b"id,text\nSYN-111,account password\nSYN-111,wifi network\n")
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(proc.stdout)
        self.assertIn("conflicting duplicate", proc.stderr)

    def test_bad_header_fails_without_echo(self):
        proc = self.custom(b"agent,PLUM_FIELD\nSYN-111,account password\n")
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(proc.stdout)
        self.assertNotIn("PLUM_FIELD", proc.stderr)

    def test_empty_body_refuses_whole_batch(self):
        proc = self.custom(b"id,text\nSYN-101,account password\nSYN-102,\n")
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(proc.stdout)
        self.assertIn("invalid text at data row 2", proc.stderr)

    def test_malformed_utf8_fails(self):
        proc = self.custom(b"id,text\nSYN-111,\xff\n")
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(proc.stdout)

    def test_limit_exceeds_64_kib(self):
        proc = self.custom(b"id,text\n" + b"X" * 65536)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("64 KiB", proc.stderr)

    def test_evaluation_cli(self):
        proc = self.invoke("evaluate")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["correct"], 9)


if __name__ == "__main__":
    unittest.main()
