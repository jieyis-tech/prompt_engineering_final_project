from __future__ import annotations

"""
Dataset loading and unified wrappers.

We provide a minimal interface for reasoning evaluation: given a dataset
name and split, return a list of unified QA examples:
- question: text that will be fed to the LLM
- choices: list of options if it is a multiple‑choice question, else None
- answer: gold answer as a string (evaluation does string / light parsing)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Dict, Any
import json
import re


DATA_DIR_DEFAULT = Path("data")


@dataclass
class QAExample:
    id: str
    question: str
    answer: str
    choices: Optional[List[str]] = None  # used for multiple‑choice questions
    meta: Optional[Dict[str, Any]] = None


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


_GSM8K_ANSWER_RE = re.compile(r"####\s*(.+)")


def _parse_gsm8k_answer(answer: str) -> str:
    """
    GSM8K answers are on the last line, like "#### 72".
    We take the part after "####" and lightly clean it.
    """
    m = _GSM8K_ANSWER_RE.search(answer)
    if not m:
        # Fallback: take the last line
        last = answer.strip().splitlines()[-1].strip()
        return last.lstrip("# ").strip()
    val = m.group(1).strip()
    # Strip trailing dots or spaces
    val = val.rstrip(". ")
    return val


def load_gsm8k(split: str = "test", data_dir: Path = DATA_DIR_DEFAULT, max_examples: Optional[int] = None) -> List[QAExample]:
    path = data_dir / "gsm8k" / f"{split}.jsonl"
    examples: List[QAExample] = []
    for idx, row in enumerate(_read_jsonl(path)):
        q = row["question"].strip()
        ans = _parse_gsm8k_answer(row["answer"])
        examples.append(QAExample(id=f"gsm8k-{split}-{idx}", question=q, answer=ans))
        if max_examples is not None and len(examples) >= max_examples:
            break
    return examples


def _strip_float_str(s: str) -> str:
    """Normalize strings like '19766.0' into '19766'."""
    s = str(s).strip()
    if re.fullmatch(r"-?\d+\.0", s):
        return s[:-2]
    return s


def load_multiarith(split: str = "test", data_dir: Path = DATA_DIR_DEFAULT, max_examples: Optional[int] = None) -> List[QAExample]:
    path = data_dir / "multiarith" / f"{split}.jsonl"
    examples: List[QAExample] = []
    for idx, row in enumerate(_read_jsonl(path)):
        q = row["question"].strip()
        ans = _strip_float_str(row["final_ans"])
        examples.append(QAExample(id=f"multiarith-{split}-{idx}", question=q, answer=ans))
        if max_examples is not None and len(examples) >= max_examples:
            break
    return examples


def load_lila_subset(name: str, split: str = "train", data_dir: Path = DATA_DIR_DEFAULT, max_examples: Optional[int] = None) -> List[QAExample]:
    """
    Load pre‑exported LILA subsets (addsub / singleop / singleq) from jsonl.
    Expected fields: input, output_answer, split, dataset.
    """
    path = data_dir / name / f"{split}.jsonl"
    examples: List[QAExample] = []
    for idx, row in enumerate(_read_jsonl(path)):
        if row.get("split") and row["split"] != split and split != "train":
            # download_datasets.py writes three splits into separate files;
            # keep this extra filter just in case.
            continue
        q = str(row["input"]).strip()
        ans = _strip_float_str(row["output_answer"])
        examples.append(QAExample(id=f"{name}-{split}-{idx}", question=q, answer=ans))
        if max_examples is not None and len(examples) >= max_examples:
            break
    return examples


def load_svamp(split: str = "test", data_dir: Path = DATA_DIR_DEFAULT, max_examples: Optional[int] = None) -> List[QAExample]:
    path = data_dir / "svamp" / f"{split}.jsonl"
    examples: List[QAExample] = []
    for idx, row in enumerate(_read_jsonl(path)):
        q = row.get("question_concat") or (row["Body"] + " " + row["Question"])
        ans = _strip_float_str(row["Answer"])
        examples.append(QAExample(id=f"svamp-{split}-{idx}", question=q.strip(), answer=ans))
        if max_examples is not None and len(examples) >= max_examples:
            break
    return examples


def load_asdiv(split: str = "validation", data_dir: Path = DATA_DIR_DEFAULT, max_examples: Optional[int] = None) -> List[QAExample]:
    path = data_dir / "asdiv" / f"{split}.jsonl"
    examples: List[QAExample] = []
    for idx, row in enumerate(_read_jsonl(path)):
        q = (row["body"] + " " + row["question"]).strip()
        # answers may contain units; keep the full string
        ans = row["answer"].strip()
        examples.append(QAExample(id=f"asdiv-{split}-{idx}", question=q, answer=ans))
        if max_examples is not None and len(examples) >= max_examples:
            break
    return examples


def load_commonsense_qa(split: str = "validation", data_dir: Path = DATA_DIR_DEFAULT, max_examples: Optional[int] = None) -> List[QAExample]:
    path = data_dir / "commonsense_qa" / f"{split}.jsonl"
    examples: List[QAExample] = []
    for idx, row in enumerate(_read_jsonl(path)):
        q = row["question"].strip()
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        options = [f"{lab}) {txt}" for lab, txt in zip(labels, texts)]
        ans = row["answerKey"].strip()
        examples.append(QAExample(id=f"csqa-{split}-{idx}", question=q, answer=ans, choices=options))
        if max_examples is not None and len(examples) >= max_examples:
            break
    return examples


def load_arc(split: str = "validation", data_dir: Path = DATA_DIR_DEFAULT, easy: bool = False, max_examples: Optional[int] = None) -> List[QAExample]:
    name = "arc_easy" if easy else "arc_challenge"
    path = data_dir / name / f"{split}.jsonl"
    examples: List[QAExample] = []
    for idx, row in enumerate(_read_jsonl(path)):
        q = row["question"].strip()
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        options = [f"{lab}) {txt}" for lab, txt in zip(labels, texts)]
        ans = row["answerKey"].strip()
        examples.append(QAExample(id=f"{name}-{split}-{idx}", question=q, answer=ans, choices=options))
        if max_examples is not None and len(examples) >= max_examples:
            break
    return examples


def load_strategyqa(split: str = "test", data_dir: Path = DATA_DIR_DEFAULT, max_examples: Optional[int] = None) -> List[QAExample]:
    path = data_dir / "strategyqa" / f"{split}.jsonl"
    examples: List[QAExample] = []
    for idx, row in enumerate(_read_jsonl(path)):
        q = row["question"].strip()
        # answer is a boolean
        ans = "yes" if bool(row["answer"]) else "no"
        examples.append(QAExample(id=f"strategyqa-{split}-{idx}", question=q, answer=ans.lower(), meta={"term": row.get("term")}))
        if max_examples is not None and len(examples) >= max_examples:
            break
    return examples


DATASET_LOADERS = {
    "gsm8k": load_gsm8k,
    "multiarith": load_multiarith,
    "addsub": lambda split="train", data_dir=DATA_DIR_DEFAULT, max_examples=None: load_lila_subset("addsub", split, data_dir, max_examples),
    "singleop": lambda split="train", data_dir=DATA_DIR_DEFAULT, max_examples=None: load_lila_subset("singleop", split, data_dir, max_examples),
    "singleq": lambda split="train", data_dir=DATA_DIR_DEFAULT, max_examples=None: load_lila_subset("singleq", split, data_dir, max_examples),
    "svamp": load_svamp,
    "asdiv": load_asdiv,
    "commonsense_qa": load_commonsense_qa,
    "arc_challenge": lambda split="validation", data_dir=DATA_DIR_DEFAULT, max_examples=None: load_arc(split, data_dir, easy=False, max_examples=max_examples),
    "arc_easy": lambda split="validation", data_dir=DATA_DIR_DEFAULT, max_examples=None: load_arc(split, data_dir, easy=True, max_examples=max_examples),
    "strategyqa": load_strategyqa,
}


def load_dataset_by_name(
    name: str,
    split: str = "test",
    data_dir: Path | str = DATA_DIR_DEFAULT,
    max_examples: Optional[int] = None,
) -> List[QAExample]:
    """
    Unified public entry point for loading datasets by name.
    """
    if isinstance(data_dir, str):
        data_dir = Path(data_dir)
    if name not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASET_LOADERS.keys())}")
    loader = DATASET_LOADERS[name]
    return loader(split=split, data_dir=data_dir, max_examples=max_examples)

