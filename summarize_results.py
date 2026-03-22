#!/usr/bin/env python3
"""
Summarize results from runs launched with --all_datasets, computing
per‑subset accuracy and printing tables compatible with the paper’s
Table 2 / Table 3 format.

- The summary is written to a file (by default runs/<...>/summary.txt)
  and also printed to stdout.
- Paper-style tables: subsets as columns, each row is a method
  (e.g. Self-Consistency), matching Table 2/3.

Example:
  python summarize_results.py --results_dir results --provider dummy \\
      --model MiniMaxAI/MiniMax-M2.5 --total_max_examples 25 --min_per_dataset 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metrics import accuracy_with_details
from run_experiments import EVAL_SPLITS, _checkpoint_path, _model_slug

    # Paper Table 2 column order (arithmetic)
PAPER_ARITHMETIC = ["addsub", "multiarith", "asdiv", "svamp", "gsm8k"]
    # Paper Table 3 column order (commonsense + ARC)
PAPER_COMMONSENSE = ["commonsense_qa", "strategyqa", "arc_easy", "arc_challenge"]


def load_result_jsonl(path: Path) -> tuple[list[str], list[str]]:
    preds, golds = [], []
    if not path.exists():
        return preds, golds
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("skipped"):
                continue
            preds.append(row["pred"])
            golds.append(row["gold"])
    return preds, golds


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize per-subset accuracy (paper-style tables)")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--provider", type=str, default="dummy")
    parser.add_argument("--model", type=str, default="MiniMaxAI/MiniMax-M2.5")
    parser.add_argument("--method", type=str, default="self-consistency")
    parser.add_argument("--num_samples", type=int, default=9)
    parser.add_argument("--total_max_examples", type=int, default=1388)
    parser.add_argument(
        "--min_per_dataset",
        type=int,
        default=100,
        help="Same value as used when running experiments; helps locate sampling_plan_m{total}_min{n}.json.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Optional explicit output path; by default writes summary.txt into the run directory.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    plan_name = f"sampling_plan_m{args.total_max_examples}.json" if args.min_per_dataset <= 0 else f"sampling_plan_m{args.total_max_examples}_min{args.min_per_dataset}.json"
    plan_path = results_dir / "plans" / plan_name
    if not plan_path.exists():
        print(f"Sampling plan not found: {plan_path}")
        print("Please first run: python run_experiments.py --all_datasets --total_max_examples ...")
        return
    run_dir = results_dir / "runs" / f"{args.provider}_{_model_slug(args.model)}_n{args.num_samples}_m{args.total_max_examples}"
    if not run_dir.exists():
        print(f"Run directory not found: {run_dir}")
        return

    with plan_path.open("r", encoding="utf-8") as f:
        plan = json.load(f)
    per_dataset = plan.get("per_dataset", {})
    total_planned = sum(per_dataset.values())

    # Collect per-dataset accuracies (for paper-style tables)
    acc_by_ds: dict[str, float] = {}
    rows = []
    total_correct = 0
    total_n = 0

    for ds_name, n in per_dataset.items():
        if n <= 0:
            continue
        split = EVAL_SPLITS.get(ds_name, "test")
        ckpt = _checkpoint_path(
            run_dir, ds_name, split, args.method, args.provider, args.model,
            args.num_samples, n,
        )
        preds, golds = load_result_jsonl(ckpt)
        ran = len(preds)
        if ran == 0:
            acc_str = f"INCOMPLETE (0/{n})"
            acc_val = None
            correct = 0
        elif ran < n:
            acc, _, correct = accuracy_with_details(preds, golds)
            acc_str = f"{acc:.2%} (INCOMPLETE {ran}/{n})"
            acc_val = round(acc * 100, 1)
        else:
            acc, _, correct = accuracy_with_details(preds, golds)
            acc_str = f"{acc:.2%}"
            acc_val = round(acc * 100, 1)
        acc_by_ds[ds_name] = acc_val
        total_correct += correct
        total_n += ran
        rows.append((ds_name, n, ran, correct, acc_str))

    overall = total_correct / total_n if total_n else 0.0

    # Paper Table 2 format: Method | AddSub | MultiArith | ASDiv | SVAMP | GSM8K
    def paper_row(col_names: list[str], method_label: str) -> str:
        parts = [method_label]
        for c in col_names:
            v = acc_by_ds.get(c)
            parts.append(f"{v:.1f}" if v is not None else "—")
        return " | ".join(parts)

    lines = []
    lines.append("")
    lines.append("=" * 70)
    lines.append(f"  Results summary (model={args.model}, total_planned={total_planned}, method={args.method})")
    lines.append("=" * 70)
    lines.append(f"  {'Subset':<20} {'Planned':<8} {'Run':<8} {'Correct':<8} {'Accuracy'}")
    lines.append("-" * 70)
    for ds_name, planned, ran, correct, acc_str in rows:
        lines.append(f"  {ds_name:<20} {planned:<6} {ran:<6} {correct:<6} {acc_str}")
    lines.append("-" * 70)
    lines.append(f"  {'(Total)':<20} {total_planned:<8} {total_n:<8} {total_correct:<8} {overall:.2%}")
    lines.append("=" * 70)
    lines.append("")
    lines.append("  [Paper-style Table 2] Arithmetic reasoning (subsets as columns)")
    lines.append("-" * 70)
    # Column names consistent with paper Table 2
    arith_names = ["AddSub", "MultiArith", "ASDiv", "SVAMP", "GSM8K"]
    header_arith = "Method | " + " | ".join(arith_names)
    lines.append("  " + header_arith)
    lines.append("  " + " | ".join(["---"] * (len(PAPER_ARITHMETIC) + 1)))
    model_short = args.model.split("/")[-1] if "/" in args.model else args.model
    line_arith = "  " + paper_row(PAPER_ARITHMETIC, f"{model_short} {args.method}")
    lines.append(line_arith)
    lines.append("")
    lines.append("  [Paper-style Table 3] Commonsense reasoning (subsets as columns)")
    lines.append("-" * 70)
    # Column names consistent with paper Table 3: CSQA, StrategyQA, ARC-e, ARC-c
    cs_names = ["CSQA", "StrategyQA", "ARC-e", "ARC-c"]
    header_cs = "Method | " + " | ".join(cs_names)
    lines.append("  " + header_cs)
    lines.append("  " + " | ".join(["---"] * (len(PAPER_COMMONSENSE) + 1)))
    line_cs = "  " + paper_row(PAPER_COMMONSENSE, f"{model_short} {args.method}")
    lines.append(line_cs)
    lines.append("")
    lines.append("=" * 70)
    lines.append(f"  Run directory: {run_dir}")
    lines.append("")

    text = "\n".join(lines)

    # Write to file; include method in filename to avoid cot/sc overwriting each other
    out_path = args.output
    if not out_path:
        out_path = run_dir / f"summary_{args.method}.txt"
    else:
        out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"Summary table written to: {out_path}")

    # Also print to stdout
    print(text)


if __name__ == "__main__":
    main()
