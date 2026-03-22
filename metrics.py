from __future__ import annotations

"""
Simple evaluation metrics.
"""

from typing import List, Tuple


def accuracy(preds: List[str], golds: List[str]) -> float:
    assert len(preds) == len(golds)
    if not preds:
        return 0.0
    correct = 0
    for p, g in zip(preds, golds):
        if normalize_answer(p) == normalize_answer(g):
            correct += 1
    return correct / len(preds)


def normalize_answer(s: str) -> str:
    """
    Roughly normalize numeric / string answers to make comparison easier.
    - strip whitespace, case, markdown bold;
    - remove trailing punctuation;
    - MCQ labels: "C) drought" → "c", "(a)" → "a";
    - convert strings like '19766.0' into '19766';
    - extract first numeric substring from longer phrases.
    """
    import re

    s = str(s).strip()
    # Strip markdown bold markers.
    s = s.replace("**", "")
    # Remove trailing dot
    if s.endswith("."):
        s = s[:-1]
    s = s.strip().lower()

    # MCQ label extraction (run early to avoid stripping "(a)" as a unit).
    # Matches: "a", "(a)", "c) drought", "(b) some text", etc.
    mcq = re.match(r"^\(?([a-e])\)?\s*(?:\S.*)?$", s)
    if mcq:
        return mcq.group(1)

    # Yes / no normalization.
    if s in ("yes", "no", "true", "false"):
        return s

    # Drop trailing parenthesized units, e.g. '9 (apples)' -> '9'
    if "(" in s and s.endswith(")"):
        s = s.split("(", 1)[0].strip()

    # Handle simple float-like strings
    if re.fullmatch(r"-?\d+\.0", s):
        s = s[:-2]

    # If the answer contains a number in a longer phrase (e.g.
    # "105 pears were picked in total"), extract the first
    # numeric substring to compare against numeric gold answers.
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if m:
        return m.group(0)
    return s


def accuracy_with_details(preds: List[str], golds: List[str]) -> Tuple[float, int, int]:
    acc = accuracy(preds, golds)
    return acc, len(preds), int(round(acc * len(preds)))

