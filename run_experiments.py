from __future__ import annotations

"""
Main experiment entry script:
- run CoT / Self-Consistency on specified datasets
- default: 10 reasoning paths per example (1 CoT + 9 SC)
- “1388” = total number of sampled examples across all datasets
  (each subset gets a portion; different models use the same sampled set)
- supports checkpointing: results are appended line by line; re-running
  the same command resumes from where it stopped
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed, FIRST_COMPLETED, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from datasets_config import load_dataset_by_name, QAExample
from llm_interface import get_llm
from cot_prompting import (
    build_arithmetic_cot_prompt,
    build_arc_cot_prompt,
    build_commonsenseqa_cot_prompt,
    build_strategyqa_cot_prompt,
    build_gsm8k_cot_prompt,
    build_direct_arithmetic_prompt,
    build_direct_arc_prompt,
    build_direct_commonsenseqa_prompt,
    build_direct_strategyqa_prompt,
)
from self_consistency import run_cot_once, run_self_consistency
from metrics import accuracy_with_details

# Same default as in estimate_cost.py: 10 paths/question for the cost estimate.
DEFAULT_NUM_SC_SAMPLES = 9   # 1 CoT + 9 SC = 10 paths per example
DEFAULT_TOTAL_SAMPLES = 1388  # total number of sampled examples across all subsets


# ---------------------------------------------------------------------------
# Dataset-specific system prompts for chat models.
# Completion models (PaLM, GPT-3 text-davinci) naturally follow few-shot
# format, but chat models need an explicit system instruction to reliably
# produce "The answer is X." with the right X format.
# ---------------------------------------------------------------------------
_SYSTEM_ARITHMETIC = (
    "You solve math word problems step by step, following the format of "
    "the given examples exactly. Keep your reasoning concise (2-4 sentences). "
    "Use plain arithmetic (e.g. 5 * 3 = 15), NOT LaTeX or markdown. "
    "Always end with 'The answer is N.' where N is a single number."
)
_SYSTEM_MCQ = (
    "You solve multiple-choice questions step by step, following the format "
    "of the given examples exactly. Keep your reasoning concise (2-4 sentences). "
    "Use plain text, NOT LaTeX or markdown. "
    "Always end with 'The answer is (x).' where x is a single lowercase "
    "letter (a, b, c, d, or e) matching one of the Answer Choices."
)
_SYSTEM_YESNO = (
    "You answer yes/no reasoning questions step by step, following the "
    "format of the given examples exactly. Keep your reasoning concise "
    "(2-4 sentences). Always end with 'So the answer is yes.' or "
    "'So the answer is no.'"
)

# System prompts for zero-shot direct answering (no CoT, no few-shot).
# More explicit format constraints since there are no examples to guide the model.
_SYSTEM_DIRECT_ARITHMETIC = (
    "You are a math problem solver. "
    "Read the question and give the final numeric answer directly. "
    "Do NOT show step-by-step reasoning. "
    "Always end your response with 'The answer is N.' where N is a single number."
)
_SYSTEM_DIRECT_MCQ = (
    "You are a question answering assistant. "
    "Read the question and choose the correct option directly. "
    "Do NOT show step-by-step reasoning. "
    "Always end your response with 'The answer is (x).' where x is a single "
    "lowercase letter (a, b, c, d, or e) matching one of the Answer Choices."
)
_SYSTEM_DIRECT_YESNO = (
    "You are a question answering assistant. "
    "Read the yes/no question and answer directly. "
    "Do NOT show step-by-step reasoning. "
    "Always end your response with 'So the answer is yes.' or 'So the answer is no.'"
)

_DATASET_DIRECT_SYSTEM_PROMPTS: dict[str, str] = {
    "gsm8k": _SYSTEM_DIRECT_ARITHMETIC,
    "svamp": _SYSTEM_DIRECT_ARITHMETIC,
    "multiarith": _SYSTEM_DIRECT_ARITHMETIC,
    "addsub": _SYSTEM_DIRECT_ARITHMETIC,
    "singleop": _SYSTEM_DIRECT_ARITHMETIC,
    "singleq": _SYSTEM_DIRECT_ARITHMETIC,
    "asdiv": _SYSTEM_DIRECT_ARITHMETIC,
    "commonsense_qa": _SYSTEM_DIRECT_MCQ,
    "arc_challenge": _SYSTEM_DIRECT_MCQ,
    "arc_easy": _SYSTEM_DIRECT_MCQ,
    "strategyqa": _SYSTEM_DIRECT_YESNO,
}

_DATASET_SYSTEM_PROMPTS: dict[str, str] = {
    "gsm8k": _SYSTEM_ARITHMETIC,
    "svamp": _SYSTEM_ARITHMETIC,
    "multiarith": _SYSTEM_ARITHMETIC,
    "addsub": _SYSTEM_ARITHMETIC,
    "singleop": _SYSTEM_ARITHMETIC,
    "singleq": _SYSTEM_ARITHMETIC,
    "asdiv": _SYSTEM_ARITHMETIC,

    "commonsense_qa": _SYSTEM_MCQ,
    "arc_challenge": _SYSTEM_MCQ,
    "arc_easy": _SYSTEM_MCQ,
    "strategyqa": _SYSTEM_YESNO,
}


def _model_slug(model: str) -> str:
    return model.replace("/", "-")


def _checkpoint_path(
    results_dir: Path,
    dataset: str,
    split: str,
    method: str,
    provider: str,
    model: str,
    num_samples: int,
    max_examples: int,
) -> Path:
    slug = _model_slug(model)
    name = f"{dataset}_{split}_{method}_{provider}_{slug}_n{num_samples}_m{max_examples}.jsonl"
    return results_dir / name


def _load_checkpoint(path: Path) -> Tuple[List[str], List[str], Set[int], int]:
    """Load checkpoint, returning (preds, golds, attempted_indices, next_pool_cursor).

    Skipped entries (``"skipped": true``) are excluded from preds/golds but
    their indices are recorded so we don't re-attempt them on resume.
    ``next_pool_cursor`` is the pool index to resume iteration from.
    """
    preds: List[str] = []
    golds: List[str] = []
    attempted: Set[int] = set()
    next_cursor = 0
    if not path.exists():
        return preds, golds, attempted, next_cursor
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            idx = row.get("idx", -1)
            if idx >= 0:
                attempted.add(idx)
                next_cursor = max(next_cursor, idx + 1)
            if row.get("skipped"):
                continue
            preds.append(row["pred"])
            golds.append(row["gold"])
    return preds, golds, attempted, next_cursor


def _append_checkpoint(path: Path, pred: str, gold: str, extra: Optional[Dict[str, Any]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        data: Dict[str, Any] = {"pred": pred, "gold": gold}
        if extra:
            data.update(extra)
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def _purge_skipped_from_checkpoint(path: Path) -> int:
    """Remove all skipped entries from a checkpoint file. Returns count removed."""
    if not path.exists():
        return 0
    kept: List[str] = []
    removed = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("skipped"):
                removed += 1
            else:
                kept.append(json.dumps(row, ensure_ascii=False))
    if removed > 0:
        with path.open("w", encoding="utf-8") as f:
            for entry in kept:
                f.write(entry + "\n")
    return removed


def build_prompt(dataset: str, example: QAExample, method: str = "cot") -> str:
    """
    Build a prompt for the given dataset, example, and method.

    - "cot" / "self-consistency": few-shot CoT prompt (paper Appendix A.3).
    - "direct": zero-shot prompt with no reasoning chain or examples.
    """
    if method == "direct":
        if dataset in ("arc_challenge", "arc_easy"):
            return build_direct_arc_prompt(example.question, example.choices or [])
        if dataset == "commonsense_qa":
            return build_direct_commonsenseqa_prompt(example.question, example.choices or [])
        if dataset == "strategyqa":
            return build_direct_strategyqa_prompt(example.question)
        return build_direct_arithmetic_prompt(example.question)
    # CoT and self-consistency share the same few-shot CoT prompt.
    if dataset in ("arc_challenge", "arc_easy"):
        return build_arc_cot_prompt(example.question, example.choices or [])
    if dataset == "commonsense_qa":
        return build_commonsenseqa_cot_prompt(example.question, example.choices or [])
    if dataset == "strategyqa":
        return build_strategyqa_cot_prompt(example.question)
    # All other arithmetic datasets (GSM8K, SVAMP, MultiArith, AddSub,
    # SingleOp, SingleQ, ASDiv) share the same 8 exemplars.
    return build_arithmetic_cot_prompt(example.question)


_print_lock = threading.Lock()


def _tprint(tag: str, msg: str) -> None:
    """Thread-safe print with dataset tag prefix."""
    with _print_lock:
        print(f"[{tag}] {msg}")


def run_on_dataset(
    dataset: str,
    method: str,
    split: str,
    data_dir: Path,
    provider: str,
    model: str,
    num_samples: int,
    max_examples: int | None,
    temperature_cot: float,
    temperature_sc: float,
    max_tokens: int,
    results_dir: Path,
) -> None:
    tag = dataset
    target = max_examples or 0

    _tprint(tag, f"Loading {dataset} ({split}), {target} examples …")
    examples: List[QAExample] = load_dataset_by_name(
        dataset, split=split, data_dir=data_dir, max_examples=target,
    )
    total = len(examples)
    _tprint(tag, f"{total} examples loaded")

    ckpt_path = _checkpoint_path(
        results_dir, dataset, split, method, provider, model, num_samples, target,
    )
    preds, golds, attempted, cursor = _load_checkpoint(ckpt_path)
    completed = len(preds)
    skipped_count = len(attempted) - completed

    if len(attempted) >= total:
        _tprint(tag, "Already done; skipping.")
        acc, n, c = accuracy_with_details(preds, golds)
        _tprint(tag, f"Accuracy = {acc:.4f} ({c}/{n})")
        return
    if completed > 0:
        _tprint(tag, f"Resuming: {completed}/{total} done, {skipped_count} skipped")

    llm = get_llm(provider=provider, model=model)
    if method == "direct":
        sys_prompt = _DATASET_DIRECT_SYSTEM_PROMPTS.get(dataset, _SYSTEM_DIRECT_ARITHMETIC)
    else:
        sys_prompt = _DATASET_SYSTEM_PROMPTS.get(dataset, _SYSTEM_ARITHMETIC)

    for idx in range(total):
        if idx in attempted:
            continue

        ex = examples[idx]
        prompt = build_prompt(dataset, ex, method=method)
        is_empty = False

        try:
            if method in ("cot", "direct"):
                full_text, ans = run_cot_once(
                    llm, prompt,
                    temperature=temperature_cot,
                    max_tokens=max_tokens,
                    system_prompt=sys_prompt,
                )
                is_empty = not ans.strip()
                extra: Dict[str, Any] = {"raw": full_text, "idx": idx}
            elif method == "self-consistency":
                paths, ans = run_self_consistency(
                    llm, prompt,
                    num_samples=num_samples,
                    temperature=temperature_sc,
                    max_tokens=max_tokens,
                    system_prompt=sys_prompt,
                )
                is_empty = all(not p.strip() for p in paths)
                extra = {"paths": paths, "idx": idx}
            else:
                raise ValueError(f"Unknown method: {method}")
        except Exception as e:
            _tprint(tag, f"[ERROR] #{idx} failed: {e}")
            raise

        attempted.add(idx)

        if is_empty:
            skipped_count += 1
            _append_checkpoint(ckpt_path, "", ex.answer,
                               extra={**extra, "skipped": True})
            _tprint(tag, f"[SKIP] #{idx}: all empty "
                         f"({completed}/{total} done, {skipped_count} skipped)")
            continue

        preds.append(ans)
        golds.append(ex.answer)
        completed += 1
        _append_checkpoint(ckpt_path, ans, ex.answer, extra=extra)
        _tprint(tag, f"{completed}/{total} done  pred={ans!r}  gold={ex.answer!r}")

    acc, n, c = accuracy_with_details(preds, golds)
    if skipped_count > 0:
        _tprint(tag, f"FINISHED — {c}/{n} correct, accuracy={acc:.4f} "
                      f"({skipped_count} skipped / incomplete)")
    else:
        _tprint(tag, f"FINISHED — {c}/{n} correct, accuracy={acc:.4f}")


# ---------------------------------------------------------------------------
# Per-example parallel execution engine
# ---------------------------------------------------------------------------

@dataclass
class DatasetState:
    """Thread-safe state tracker for one dataset during parallel execution."""
    dataset: str
    target: int
    pool: List[QAExample]
    ckpt_path: Path
    sys_prompt: str
    preds: List[str] = field(default_factory=list)
    golds: List[str] = field(default_factory=list)
    attempted: Set[int] = field(default_factory=set)
    completed: int = 0
    skipped: int = 0
    cursor: int = 0
    done: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def next_example(self) -> Optional[Tuple[int, QAExample]]:
        """Return (pool_idx, example) for the next unprocessed item, or None."""
        with self.lock:
            while self.cursor < len(self.pool):
                idx = self.cursor
                self.cursor += 1
                if idx not in self.attempted:
                    return (idx, self.pool[idx])
            self.done = True
            return None

    def record(self, idx: int, ans: str, gold: str, extra: Dict[str, Any],
               is_empty: bool) -> None:
        with self.lock:
            self.attempted.add(idx)
            if is_empty:
                self.skipped += 1
                _append_checkpoint(self.ckpt_path, "", gold,
                                   extra={**extra, "skipped": True})
                _tprint(self.dataset,
                        f"[SKIP] #{idx}: all empty "
                        f"({self.completed}/{self.target} done, "
                        f"{self.skipped} skipped)")
            else:
                self.preds.append(ans)
                self.golds.append(gold)
                self.completed += 1
                _append_checkpoint(self.ckpt_path, ans, gold, extra=extra)
                _tprint(self.dataset,
                        f"{self.completed}/{self.target} done  "
                        f"pred={ans!r}  gold={gold!r}")
            if len(self.attempted) >= len(self.pool):
                self.done = True


def _process_one(
    state: DatasetState,
    idx: int,
    ex: QAExample,
    llm: Any,
    method: str,
    temperature_cot: float,
    temperature_sc: float,
    num_samples: int,
    max_tokens: int,
) -> None:
    """Process a single example (runs inside a thread-pool worker)."""
    prompt = build_prompt(state.dataset, ex, method=method)
    if method in ("cot", "direct"):
        full_text, ans = run_cot_once(
            llm, prompt,
            temperature=temperature_cot,
            max_tokens=max_tokens,
            system_prompt=state.sys_prompt,
        )
        is_empty = not ans.strip()
        extra: Dict[str, Any] = {"raw": full_text, "idx": idx}
    elif method == "self-consistency":
        paths, ans = run_self_consistency(
            llm, prompt,
            num_samples=num_samples,
            temperature=temperature_sc,
            max_tokens=max_tokens,
            system_prompt=state.sys_prompt,
        )
        is_empty = all(not p.strip() for p in paths)
        extra = {"paths": paths, "idx": idx}
    else:
        raise ValueError(f"Unknown method: {method}")
    state.record(idx, ans, ex.answer, extra, is_empty)


def run_all_parallel(
    dataset_configs: List[Tuple[str, int]],
    method: str,
    data_dir: Path,
    provider: str,
    model: str,
    num_samples: int,
    temperature_cot: float,
    temperature_sc: float,
    max_tokens: int,
    run_dir: Path,
    max_workers: int = 12,
) -> None:
    """Run all datasets sharing a single thread pool at the example level."""
    llm = get_llm(provider=provider, model=model)
    states: Dict[str, DatasetState] = {}

    for ds_name, n_examples in dataset_configs:
        split = EVAL_SPLITS.get(ds_name, "test")
        _tprint(ds_name, f"Loading {ds_name} ({split}), {n_examples} examples …")
        pool = load_dataset_by_name(ds_name, split=split, data_dir=data_dir,
                                    max_examples=n_examples)
        ckpt_path = _checkpoint_path(
            run_dir, ds_name, split, method, provider, model,
            num_samples, n_examples,
        )
        preds, golds, attempted, _cursor = _load_checkpoint(ckpt_path)
        completed = len(preds)
        skipped = len(attempted) - completed
        if method == "direct":
            sys_prompt = _DATASET_DIRECT_SYSTEM_PROMPTS.get(ds_name, _SYSTEM_DIRECT_ARITHMETIC)
        else:
            sys_prompt = _DATASET_SYSTEM_PROMPTS.get(ds_name, _SYSTEM_ARITHMETIC)
        all_done = len(attempted) >= len(pool)
        st = DatasetState(
            dataset=ds_name, target=n_examples, pool=pool,
            ckpt_path=ckpt_path, sys_prompt=sys_prompt,
            preds=preds, golds=golds, attempted=attempted,
            completed=completed, skipped=skipped, cursor=0,
            done=all_done,
        )
        states[ds_name] = st
        _tprint(ds_name, f"{len(pool)} loaded, "
                         f"resumed {completed}/{n_examples} done "
                         f"({skipped} skipped)")

    active = [s for s in states.values() if not s.done]
    if not active:
        print("All datasets already complete.")
        return

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        pending: Dict[Any, Tuple[DatasetState, int]] = {}

        def _fill() -> None:
            """Submit work round-robin across active datasets to fill the pool."""
            active_ds = [s for s in states.values() if not s.done]
            while active_ds and len(pending) < max_workers:
                made_progress = False
                for s in active_ds:
                    if len(pending) >= max_workers:
                        break
                    item = s.next_example()
                    if item is None:
                        continue
                    idx, ex = item
                    fut = executor.submit(
                        _process_one, s, idx, ex, llm, method,
                        temperature_cot, temperature_sc,
                        num_samples, max_tokens,
                    )
                    pending[fut] = (s, idx)
                    made_progress = True
                if not made_progress:
                    break
                active_ds = [s for s in states.values() if not s.done]

        def _is_fatal(exc: Exception) -> bool:
            """402 credit-limit or 401 auth errors should stop the whole run."""
            msg = str(exc).lower()
            return any(s in msg for s in ("402", "credit limit", "401", "unauthorized"))

        _fill()
        fatal_error: Optional[Exception] = None
        while pending and fatal_error is None:
            done_futs, _ = wait(set(pending.keys()), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                state_ref, ex_idx = pending.pop(fut)
                try:
                    fut.result()
                except Exception as exc:
                    if _is_fatal(exc):
                        _tprint(state_ref.dataset,
                                f"[FATAL] {exc}")
                        fatal_error = exc
                        break
                    _tprint(state_ref.dataset,
                            f"[API ERROR] pool[{ex_idx}]: {exc}")
                    with state_ref.lock:
                        state_ref.attempted.add(ex_idx)
                        state_ref.skipped += 1
                    _append_checkpoint(
                        state_ref.ckpt_path, "", state_ref.pool[ex_idx].answer,
                        extra={"idx": ex_idx, "skipped": True,
                               "error": str(exc)[:200]},
                    )
            if fatal_error is None:
                _fill()

        if fatal_error is not None:
            for fut in list(pending.keys()):
                fut.cancel()
            for fut in list(pending.keys()):
                try:
                    fut.result()
                except Exception:
                    pass
            pending.clear()
            print(f"\n{'='*70}")
            print(f"  STOPPED: {fatal_error}")
            print(f"  Progress has been saved. After fixing the issue,")
            print(f"  re-run the same command (without --retry_skipped) to resume.")
            print(f"{'='*70}\n")

    for s in states.values():
        acc, n, c = accuracy_with_details(s.preds, s.golds)
        if s.skipped > 0:
            _tprint(s.dataset, f"FINISHED — {c}/{n} correct, accuracy={acc:.4f} "
                               f"({s.skipped} skipped / incomplete)")
        else:
            _tprint(s.dataset, f"FINISHED — {c}/{n} correct, accuracy={acc:.4f}")


EVAL_SIZES = {
    "gsm8k": 1319,
    "svamp": 300,
    "multiarith": 180,
    "addsub": 109,
    "singleop": 159,
    "singleq": 109,
    "asdiv": 2305,
    "commonsense_qa": 1221,
    "strategyqa": 687,
    "arc_challenge": 1172,
    "arc_easy": 2376,
}
EVAL_SPLITS = {
    "gsm8k": "test",
    "svamp": "test",
    "multiarith": "test",
    "addsub": "test",
    "singleop": "test",
    "singleq": "test",
    "asdiv": "validation",
    "commonsense_qa": "validation",
    "strategyqa": "test",
    "arc_challenge": "validation",
    "arc_easy": "validation",
}


def _compute_per_dataset_counts(
    total_cap: int,
    eval_sizes: Dict[str, int],
    min_per_dataset: int = 0,
) -> Dict[str, int]:
    """
    Allocate total_cap examples across datasets, ensuring the sum is
    exactly total_cap and no dataset exceeds its available size.
    If min_per_dataset > 0: first allocate at least min_per_dataset to
    each subset (capped by its size), then distribute the remaining
    capacity proportionally by remaining headroom.
    """
    if min_per_dataset > 0:
        # Each subset gets at least min_per_dataset (but not more than its size)
        per_ds = {d: min(min_per_dataset, eval_sizes.get(d, 0)) for d in eval_sizes}
        s = sum(per_ds.values())
        if s > total_cap:
            # Not enough total capacity to satisfy the per‑subset minimum
            raise ValueError(
                f"total_cap={total_cap} is too small to guarantee "
                f"{min_per_dataset} per subset (needs at least {s})."
            )
        remaining = total_cap - s
        if remaining <= 0:
            return per_ds
        # Headroom per subset = size - already allocated
        headroom = {d: max(0, eval_sizes.get(d, 0) - per_ds[d]) for d in eval_sizes}
        total_headroom = sum(headroom.values())
        if total_headroom <= 0:
            return per_ds
        # Distribute remaining proportionally to headroom
        for d in eval_sizes:
            add = round(remaining * headroom[d] / total_headroom) if total_headroom else 0
            add = min(add, headroom[d])
            per_ds[d] += add
        s = sum(per_ds.values())
        # Adjust to reach total_cap exactly
        while s < total_cap:
            for k in sorted(per_ds.keys(), key=lambda x: -headroom.get(x, 0)):
                if per_ds[k] < eval_sizes.get(k, 0) and s < total_cap:
                    per_ds[k] += 1
                    s += 1
                    break
            else:
                break
        while s > total_cap:
            for k in sorted(per_ds.keys(), key=lambda x: -per_ds[x]):
                if per_ds[k] > min_per_dataset and s > total_cap:
                    per_ds[k] -= 1
                    s -= 1
                    break
            else:
                break
        return per_ds

    total_size = sum(eval_sizes.get(d, 0) for d in eval_sizes)
    if total_size <= 0:
        return {d: 0 for d in eval_sizes}
    per_ds = {}
    for d, size in eval_sizes.items():
        n = max(0, round(total_cap * size / total_size))
        per_ds[d] = min(n, size)
    s = sum(per_ds.values())
    while s < total_cap:
        added = False
        for k in sorted(per_ds.keys(), key=lambda x: -eval_sizes.get(x, 0)):
            if per_ds[k] < eval_sizes.get(k, 0) and s < total_cap:
                per_ds[k] += 1
                s += 1
                added = True
                break
        if not added:
            break
    while s > total_cap:
        for k in sorted(per_ds.keys(), key=lambda x: -per_ds[x]):
            if per_ds[k] > 0 and s > total_cap:
                per_ds[k] -= 1
                s -= 1
                break
    return per_ds


def _get_or_create_sampling_plan(
    results_dir: Path,
    total_cap: int,
    eval_sizes: Dict[str, int],
    min_per_dataset: int = 0,
) -> Dict[str, int]:
    """
    Get or create a sampling plan with total_cap examples across all
    datasets (per‑subset counts).
    If min_per_dataset > 0, guarantee at least that many examples per
    subset before distributing the remaining capacity.
    If a matching plan file already exists, reuse it so different models
    evaluate on the same set of questions.
    """
    plans_dir = results_dir / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    plan_name = (
        f"sampling_plan_m{total_cap}.json"
        if min_per_dataset <= 0
        else f"sampling_plan_m{total_cap}_min{min_per_dataset}.json"
    )
    plan_path = plans_dir / plan_name
    if plan_path.exists():
        with plan_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("total") == total_cap and "per_dataset" in data:
            print(
                f"Reusing existing sampling plan: {plan_path} "
                "(per‑dataset counts fixed; different models share the same questions)"
            )
            return data["per_dataset"]
    per_dataset = _compute_per_dataset_counts(total_cap, eval_sizes, min_per_dataset=min_per_dataset)
    with plan_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "total": total_cap,
                "min_per_dataset": min_per_dataset,
                "per_dataset": per_dataset,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(
        f"Saved sampling plan: {plan_path}  total={sum(per_dataset.values())} "
        f"(min_per_dataset={min_per_dataset})"
    )
    return per_dataset


def _export_samples_if_needed(
    results_dir: Path,
    data_dir: Path,
    total_cap: int,
    per_dataset: Dict[str, int],
    min_per_dataset: int = 0,
) -> None:
    """
    Export the current sample set to results/plans/samples_m{total}[_min{n}].jsonl.
    Each line is one example with: dataset, split, index, question, answer, id, choices.
    This file can be reused for later, fixed‑set experiments.
    """
    plans_dir = results_dir / "plans"
    name = f"samples_m{total_cap}.jsonl" if min_per_dataset <= 0 else f"samples_m{total_cap}_min{min_per_dataset}.jsonl"
    samples_path = plans_dir / name
    if samples_path.exists():
        return
    plans_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with samples_path.open("w", encoding="utf-8") as f:
        for ds_name, n in per_dataset.items():
            if n <= 0:
                continue
            split = EVAL_SPLITS.get(ds_name, "test")
            examples = load_dataset_by_name(ds_name, split=split, data_dir=data_dir, max_examples=n)
            for idx, ex in enumerate(examples):
                line = json.dumps({
                    "dataset": ds_name,
                    "split": split,
                    "index": idx,
                    "question": ex.question,
                    "answer": ex.answer,
                    "id": ex.id,
                    "choices": ex.choices,
                }, ensure_ascii=False) + "\n"
                f.write(line)
                count += 1
    print(
        f"Exported {count} sampled examples to {samples_path}; "
        "you can reuse this file for subsequent fixed‑set experiments."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-Consistency reproduction experiments")
    parser.add_argument(
        "--dataset",
        type=str,
        default="gsm8k",
        help="Dataset name, e.g. gsm8k, svamp. Mutually exclusive with --all_datasets.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Split to use (defaults to test/validation depending on dataset).",
    )
    parser.add_argument(
        "--all_datasets",
        action="store_true",
        help="Run on all datasets using a shared sampling plan; "
             "total sample count is controlled by --total_max_examples.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="self-consistency",
        choices=["cot", "self-consistency", "direct"],
        help="Reasoning method: single-path CoT, Self-Consistency, or direct (zero-shot, no reasoning chain).",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Root directory for downloaded datasets (same as in download_datasets.py).",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Directory to store checkpoints and run outputs; re-running resumes from here.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="together",
        help="LLM provider: dummy / openai / together.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="MiniMaxAI/MiniMax-M2.5",
        help="Model name as understood by the provider "
             "(e.g. MiniMaxAI/MiniMax-M2.5, moonshotai/Kimi-K2.5).",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=DEFAULT_NUM_SC_SAMPLES,
        help=f"Self-Consistency number of sampled paths N "
             f"(default {DEFAULT_NUM_SC_SAMPLES}, i.e. 10 paths per example).",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=50,
        help="Single-dataset mode only: maximum number of examples to run (default 50, for smoke tests).",
    )
    parser.add_argument(
        "--total_max_examples",
        type=int,
        default=DEFAULT_TOTAL_SAMPLES,
        help="When --all_datasets is set: total number of sampled examples across all datasets "
             f"(default {DEFAULT_TOTAL_SAMPLES}).",
    )
    parser.add_argument(
        "--min_per_dataset",
        type=int,
        default=100,
        help="When --all_datasets is set: minimum number of examples per subset "
             "(default 100, so each dataset has at least 100 samples).",
    )
    parser.add_argument(
        "--temperature_cot",
        type=float,
        default=0.0,
        help="Sampling temperature for single-path CoT.",
    )
    parser.add_argument(
        "--temperature_sc",
        type=float,
        default=0.7,
        help="Sampling temperature for Self-Consistency paths.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=2048,
        help="Maximum number of generation tokens per call (paper uses 128 for "
             "GPT-3; 2048 is safer for chat models with longer reasoning chains "
             "and n>1 where some APIs share the budget across paths).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=12,
        help="Number of concurrent API workers (shared across all datasets). "
             "Workers are dynamically allocated: when one dataset finishes, "
             "its workers move to remaining datasets. Default 12.",
    )
    parser.add_argument(
        "--retry_skipped",
        action="store_true",
        help="Remove all skipped entries from checkpoint files before running, "
             "so that previously skipped examples will be re-attempted.",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    max_examples = args.max_examples

    if args.all_datasets:
        total_cap = args.total_max_examples
        min_per = getattr(args, "min_per_dataset", 0)
        # 使用或创建抽样方案（每子集≥min_per_dataset 条），保证不同模型做同一批题
        per_dataset = _get_or_create_sampling_plan(results_dir, total_cap, EVAL_SIZES, min_per_dataset=min_per)
        # 导出样本到 results/plans/samples_m{total}[_min{min}].jsonl
        _export_samples_if_needed(results_dir, data_dir, total_cap, per_dataset, min_per_dataset=min_per)
        # 本次 run 的结果写入 results/runs/<provider>_<model>_n9_m1388/
        run_name = f"{args.provider}_{_model_slug(args.model)}_n{args.num_samples}_m{total_cap}"
        run_dir = results_dir / "runs" / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        tasks = [
            (ds_name, n_examples)
            for ds_name, n_examples in per_dataset.items()
            if n_examples > 0
        ]

        if args.retry_skipped:
            total_purged = 0
            for ds_name, n_examples in tasks:
                split = EVAL_SPLITS.get(ds_name, "test")
                ckpt = _checkpoint_path(
                    run_dir, ds_name, split, args.method, args.provider,
                    args.model, args.num_samples, n_examples,
                )
                removed = _purge_skipped_from_checkpoint(ckpt)
                if removed:
                    print(f"  [retry_skipped] {ds_name}: removed {removed} skipped entries")
                    total_purged += removed
            if total_purged:
                print(f"  Purged {total_purged} skipped entries total — they will be re-attempted.\n")
            else:
                print("  No skipped entries found in any checkpoint.\n")

        print(f"Running {len(tasks)} datasets with {args.parallel} parallel workers …\n")

        run_all_parallel(
            dataset_configs=tasks,
            method=args.method,
            data_dir=data_dir,
            provider=args.provider,
            model=args.model,
            num_samples=args.num_samples,
            temperature_cot=args.temperature_cot,
            temperature_sc=args.temperature_sc,
            max_tokens=args.max_tokens,
            run_dir=run_dir,
            max_workers=args.parallel,
        )

        print(f"\nAll datasets done.  Run directory: {run_dir}")
        # Automatically summarize and write summary.txt under the run directory
        import subprocess
        import sys
        script_dir = Path(__file__).resolve().parent
        subprocess.run([
            sys.executable, str(script_dir / "summarize_results.py"),
            "--results_dir", str(results_dir),
            "--provider", args.provider,
            "--model", args.model,
            "--method", args.method,
            "--num_samples", str(args.num_samples),
            "--total_max_examples", str(total_cap),
            "--min_per_dataset", str(getattr(args, "min_per_dataset", 0)),
        ], check=False, cwd=str(script_dir))
        print(f"Summary table written to: {run_dir / f'summary_{args.method}.txt'}")
        return

    split = args.split
    if split is None:
        split = EVAL_SPLITS.get(args.dataset, "test")
    run_name = f"{args.provider}_{_model_slug(args.model)}_n{args.num_samples}_m{max_examples}"
    run_dir = results_dir / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    run_on_dataset(
        dataset=args.dataset,
        method=args.method,
        split=split,
        data_dir=data_dir,
        provider=args.provider,
        model=args.model,
        num_samples=args.num_samples,
        max_examples=max_examples,
        temperature_cot=args.temperature_cot,
        temperature_sc=args.temperature_sc,
        max_tokens=args.max_tokens,
        results_dir=run_dir,
    )


if __name__ == "__main__":
    main()

