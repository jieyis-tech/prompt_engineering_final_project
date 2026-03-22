from __future__ import annotations

"""
Implement:
- single-path Chain-of-Thought (greedy / low-temperature sampling)
- Self-Consistency: sample multiple reasoning paths and select the
  final answer by majority vote over all paths
"""

from collections import Counter
from typing import List, Tuple
import re

from llm_interface import LLMClient


_ANSWER_IS_RE = re.compile(
    r"[Tt]he\s+(?:correct\s+)?answer\s+is\s*:?\s*(.+?)\.?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_ANSWER_COLON_RE = re.compile(
    r"\b[Aa]nswer\s*:\s*(.+?)\.?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_EQUALS_RE = re.compile(r"=\s*(-?\d+(?:[.,]\d+)?)")


def extract_final_answer(text: str) -> str:
    """
    Extract the final answer from model output.

    Following the paper (footnote 1, p.3):
    - We take the generated output until the start of the next "Q:" to
      avoid bleeding into the next few-shot example.
    - We find the LAST occurrence of "The answer is X" and parse X.
    - Fallback chain: "Answer: X" → last "= number" → last non-empty line.
    """
    if not text or not text.strip():
        return ""
    # Truncate at the next "Q:" (few-shot leaking guard).
    q_idx = text.find("\nQ:")
    if q_idx != -1:
        text = text[:q_idx]

    # Find the last "The answer is ..." match.
    m = None
    for m in _ANSWER_IS_RE.finditer(text):
        pass
    # Fallback: try "Answer: X" format.
    if m is None:
        for m in _ANSWER_COLON_RE.finditer(text):
            pass

    if m:
        ans = m.group(1).strip()
        # Truncate at comma/semicolon followed by explanatory text
        # e.g. "0.375, which can be rounded ..." → "0.375"
        # but preserve commas inside numbers like "1,000"
        ans = re.split(r"[,;]\s+(?=[a-zA-Z])", ans)[0]
    else:
        # Arithmetic fallback: extract the last "= <number>" result
        # (e.g. "62 - 35 = 27" → "27").
        eq = None
        for eq in _EQUALS_RE.finditer(text):
            pass
        if eq:
            ans = eq.group(1).replace(",", "")
        else:
            # Last resort: take the last non-empty line.
            lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
            if not lines:
                return ""
            ans = lines[-1]

    # Strip markdown bold markers.
    ans = ans.replace("**", "")
    # Strip trailing punctuation and common wrappers.
    ans = ans.rstrip(". ")
    # Remove wrapping parentheses, e.g. "(a)" -> "a"
    if ans.startswith("(") and ans.endswith(")"):
        ans = ans[1:-1].strip()
    return ans


_STOP_SEQUENCES = ["\nQ:"]


def run_cot_once(
    llm: LLMClient,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 256,
    system_prompt: str = "",
) -> Tuple[str, str]:
    """
    Return: (full generated text, extracted final answer).
    """
    outputs = llm.generate(
        prompt, n=1, temperature=temperature,
        max_tokens=max_tokens, stop=_STOP_SEQUENCES,
        system_prompt=system_prompt,
    )
    text = outputs[0] if outputs else ""
    ans = extract_final_answer(text)
    return text, ans


def run_self_consistency(
    llm: LLMClient,
    prompt: str,
    num_samples: int = 20,
    temperature: float = 0.7,
    max_tokens: int = 256,
    system_prompt: str = "",
) -> Tuple[List[str], str]:
    """
    Sample multiple reasoning paths and take a majority vote
    over the final answers.
    Return: (list of all generations, voted final answer).
    """
    outputs = llm.generate(
        prompt, n=num_samples, temperature=temperature,
        max_tokens=max_tokens, stop=_STOP_SEQUENCES,
        system_prompt=system_prompt,
    )
    answers = [extract_final_answer(t) for t in outputs]
    # Filter out empty / blank answers before voting so that failed
    # generations do not dominate the majority vote.
    non_empty = [a for a in answers if a.strip()]
    if not non_empty:
        return outputs, ""
    counter = Counter(non_empty)
    # Majority vote; if there is a tie, pick the lexicographically smallest.
    best_ans, _ = max(counter.items(), key=lambda kv: (kv[1], kv[0]))
    return outputs, best_ans

