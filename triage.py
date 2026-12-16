"""Classify synthetic support-email snippets locally; never send email."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
MAX_BYTES = 64 * 1024
MAX_ROWS = 500
MAX_TEXT = 500
MIN_CONFIDENCE = 0.70
MIN_GAP = 0.25
MIN_KNOWN_WORDS = 2
LABELS = ("access", "connectivity", "software")
ID_PATTERN = re.compile(r"SYN-[0-9]{3,6}", re.ASCII)
TOKEN_PATTERN = re.compile(r"[a-z]+", re.ASCII)
DRAFTS = {
    "access": "Please confirm the sign-in method and the exact error, without sharing passwords or recovery codes.",
    "connectivity": "Please confirm whether other devices are affected and when the connection last worked.",
    "software": "Please confirm the application name, version, and exact installation or launch error.",
}


class BadInput(ValueError):
    """The whole input batch is refused without emitting draft data."""


def words(text):
    return TOKEN_PATTERN.findall(text.lower())


def read_csv(path, columns):
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise BadInput("CSV exceeds 64 KiB")
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        if tuple(next(reader, ())) != columns:
            raise BadInput("unexpected CSV header")
        for index, row in enumerate(reader, start=1):
            if index > MAX_ROWS:
                raise BadInput("too many CSV records")
            if len(row) != len(columns):
                raise BadInput(f"invalid column count at data row {index}")
            key, text = (part.strip() for part in row)
            if not text or len(text) > MAX_TEXT or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
                raise BadInput(f"invalid text at data row {index}")
            yield key, text
    except (OSError, UnicodeError, csv.Error) as exc:
        # Exception messages can contain paths or raw input. Keep them private.
        raise BadInput("cannot read valid UTF-8 CSV") from exc


class Classifier:
    """Small multinomial naive Bayes model with Laplace smoothing."""

    def __init__(self, rows):
        self.counts = defaultdict(Counter)
        self.documents = Counter()
        self.vocabulary = set()
        for label, text in rows:
            tokens = words(text)
            if label not in LABELS or not tokens:
                raise BadInput("invalid training or evaluation example")
            self.counts[label].update(tokens)
            self.documents[label] += 1
            self.vocabulary.update(tokens)
        if not all(self.documents[label] >= 2 for label in LABELS):
            raise BadInput("need at least two training examples per category")
        self.totals = {label: sum(self.counts[label].values()) for label in LABELS}

    def classify(self, text):
        known = Counter(word for word in words(text) if word in self.vocabulary)
        if len(known) < MIN_KNOWN_WORDS:
            return None, None, "insufficient known vocabulary"
        n = sum(self.documents.values())
        vocab = len(self.vocabulary)
        log_scores = {}
        for label in LABELS:
            log_scores[label] = math.log(self.documents[label] / n) + sum(
                amount * math.log((self.counts[label][token] + 1) / (self.totals[label] + vocab))
                for token, amount in known.items()
            )
        best = max(log_scores.values())
        weights = {label: math.exp(value - best) for label, value in log_scores.items()}
        total_weight = sum(weights.values())
        top, runner_up = sorted(LABELS, key=weights.get, reverse=True)[:2]
        confidence = weights[top] / total_weight
        gap = (weights[top] - weights[runner_up]) / total_weight
        if confidence < MIN_CONFIDENCE or gap < MIN_GAP:
            return None, confidence, "ambiguous or low model score"
        return top, confidence, None


def triage(model, rows):
    seen = {}
    queue = []
    duplicate_count = 0
    for index, (record_id, text) in enumerate(rows, start=1):
        if not ID_PATTERN.fullmatch(record_id):
            raise BadInput(f"expected a synthetic ID at data row {index}")
        digest = sha256(text.encode("utf-8")).digest()
        if record_id in seen:
            if seen[record_id] != digest:
                raise BadInput(f"conflicting duplicate at data row {index}")
            duplicate_count += 1
            continue
        seen[record_id] = digest
        label, confidence, reason = model.classify(text)
        queue.append({
            "id": record_id,
            "category": label,
            "model_score": None if confidence is None else round(confidence, 3),
            "status": "review_no_draft" if label is None else "review_draft",
            "reason": reason,
            "draft": DRAFTS.get(label),
        })
    return {"mode": "synthetic_only_no_send", "duplicate_rows": duplicate_count, "queue": queue}


def evaluate(model, rows):
    total = correct = abstained = 0
    for label, text in rows:
        if label not in LABELS or not words(text):
            raise BadInput("invalid evaluation example")
        predicted, _, _ = model.classify(text)
        total += 1
        correct += int(predicted == label)
        abstained += int(predicted is None)
    return {"fixture": "held-out synthetic", "examples": total,
            "correct": correct, "incorrect": total - correct - abstained,
            "abstained": abstained}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="triage the bundled synthetic emails")
    commands.add_parser("evaluate", help="score a separate synthetic holdout")
    custom = commands.add_parser("triage", help="triage your own synthetic UTF-8 CSV")
    custom.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    try:
        model = Classifier(read_csv(FIXTURES / "train.csv", ("label", "text")))
        if args.action == "evaluate":
            result = evaluate(model, read_csv(FIXTURES / "heldout.csv", ("label", "text")))
        else:
            path = FIXTURES / "inbox.csv" if args.action == "demo" else args.file
            result = triage(model, read_csv(path, ("id", "text")))
        print(json.dumps(result, indent=2))
        return 0
    except BadInput as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
