#!/usr/bin/env python3
"""
Self-Consistency Improves Chain of Thought Reasoning in Language Models (ICLR 2023)
Dataset download script for reproduction.

Benchmarks used in the paper:
- Arithmetic reasoning: GSM8K, SVAMP, MAWPS(AddSub/MultiArith/SingleOp/SingleEq), ASDiv
- Commonsense reasoning: CommonsenseQA, StrategyQA, ARC (Challenge / Easy)
"""

import json
import argparse
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("Please install datasets first: pip install datasets")
    raise

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

# Full MAWPS repository = the following four subsets (expanded when using --datasets mawps)
MAWPS_SUBSETS = ("addsub", "multiarith", "singleop", "singleq")

# Datasets used in the paper and their Hugging Face configurations
DATASET_CONFIGS = {
    # ========== Arithmetic reasoning ==========
    "gsm8k": {
        "hf_id": "openai/gsm8k",
        "config": "main",
        "splits": ["train", "test"],
        "paper": "GSM8K (Cobbe et al., 2021) - grade school math word problems",
    },
    "svamp": {
        "hf_id": "ChilleD/SVAMP",
        "config": None,
        "splits": ["train", "test"],
        "paper": "SVAMP (Patel et al., 2021) - challenging math word problems",
    },
    # ---------- Full MAWPS subsets (Koncel-Kedziorski et al., 2016) ----------
    "addsub": {
        "hf_id": "allenai/lila",
        "config": "addsub",
        "splits": ["train", "validation", "test"],
        "paper": "MAWPS - AddSub (Hosseini et al., 2014) addition/subtraction",
    },
    "multiarith": {
        "hf_id": "ChilleD/MultiArith",
        "config": None,
        "splits": ["train", "test"],
        "paper": "MAWPS - MultiArith (Roy & Roth, 2015) multi-step arithmetic",
    },
    "singleop": {
        "hf_id": "allenai/lila",
        "config": "singleop",
        "splits": ["train", "validation", "test"],
        "paper": "MAWPS - SingleOp single-step operations",
    },
    "singleq": {
        "hf_id": "allenai/lila",
        "config": "singleq",
        "splits": ["train", "validation", "test"],
        "paper": "MAWPS - SingleEq single equation",
    },
    "asdiv": {
        "hf_id": "EleutherAI/asdiv",
        "config": None,
        "splits": ["test"],  # ASDiv is typically provided as test only
        "paper": "ASDiv (Miao et al., 2020) - diverse arithmetic word problems",
    },
    # ========== Commonsense reasoning ==========
    "commonsense_qa": {
        "hf_id": "tau/commonsense_qa",
        "config": None,
        "splits": ["train", "validation", "test"],
        "paper": "CommonsenseQA (Talmor et al., 2019) - paper evaluates on dev",
    },
    "strategyqa": {
        "hf_id": "ChilleD/StrategyQA",
        "config": None,
        "splits": ["train", "test"],
        "paper": "StrategyQA (Geva et al., 2021) - yes/no questions requiring implicit reasoning",
    },
    "arc_challenge": {
        "hf_id": "allenai/ai2_arc",
        "config": "ARC-Challenge",
        "splits": ["train", "validation", "test"],
        "paper": "ARC-Challenge (Clark et al., 2018) - science reasoning (hard)",
    },
    "arc_easy": {
        "hf_id": "allenai/ai2_arc",
        "config": "ARC-Easy",
        "splits": ["train", "validation", "test"],
        "paper": "ARC-Easy (Clark et al., 2018) - science reasoning (easy)",
    },
}


def save_dataset_to_json(dataset_dict, out_dir: Path):
    """Save each split of a DatasetDict as JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, ds in dataset_dict.items():
        out_file = out_dir / f"{split_name}.jsonl"
        with open(out_file, "w", encoding="utf-8") as f:
            for i in range(len(ds)):
                row = ds[i]
                # Convert to JSON-serializable types
                row_serializable = {}
                for k, v in row.items():
                    if hasattr(v, "tolist"):
                        row_serializable[k] = v.tolist()
                    else:
                        row_serializable[k] = v
                f.write(json.dumps(row_serializable, ensure_ascii=False) + "\n")
        print(f"  Saved: {out_file} ({len(ds)} examples)")


def _load_lila_config(config_name: str):
    """
    Load a specific allenai/lila config (e.g. addsub, singleop, singleq).
    If the current datasets version disables the dataset script, try
    parquet or print manual download instructions.
    """
    # 方式 1：直接 load_dataset（旧版 datasets 可用）
    try:
        return load_dataset("allenai/lila", config_name)
    except Exception as e1:
        err_msg = str(e1).lower()
        if "script" in err_msg or "lila.py" in err_msg or "no longer supported" in err_msg:
            pass
        else:
            raise
    # 方式 2：从 Hub 的 parquet 分支下载（若存在）
    if hf_hub_download is not None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            data_files = {}
            for split in ("train", "validation", "test"):
                try:
                    path = hf_hub_download(
                        "allenai/lila",
                        f"{config_name}/{split}-00000-of-00001.parquet",
                        repo_type="dataset",
                        revision="refs/convert/parquet",
                        local_dir=tmp,
                    )
                    data_files[split] = path
                except Exception:
                    pass
            if data_files:
                return load_dataset("parquet", data_files=data_files)
    raise RuntimeError(
        f"当前 datasets 已不支持 allenai/lila 的加载脚本（配置 {config_name}）。请任选其一：\n"
        "  1) 安装较旧版本后重试: pip install 'datasets<3.0' 再运行本脚本；\n"
        f"  2) 在 https://huggingface.co/datasets/allenai/lila 选择 {config_name}，用 Data Studio 导出；\n"
        "  3) 从 https://github.com/sroy9/mawps 或 https://github.com/allenai/Lila 获取数据。"
    )


def download_one(name: str, cfg: dict, data_dir: Path, force: bool):
    """下载并保存单个数据集."""
    out_dir = data_dir / name
    if out_dir.exists() and not force:
        print(f"[跳过] {name} 已存在，使用 --force 重新下载")
        return True
    print(f"\n[下载] {name}: {cfg['paper']}")
    try:
        if cfg.get("hf_id") == "allenai/lila" and cfg.get("config"):
            ds = _load_lila_config(cfg["config"])
        elif cfg["config"]:
            ds = load_dataset(cfg["hf_id"], cfg["config"])
        else:
            ds = load_dataset(cfg["hf_id"])
        # 只保留论文用到的 splits（若存在）
        available = list(ds.keys())
        to_save = {s: ds[s] for s in cfg["splits"] if s in available}
        if not to_save:
            to_save = ds
        save_dataset_to_json(to_save, out_dir)
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download datasets used in the Self-Consistency paper")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Directory to save datasets (default: data).",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=None,
        help="Dataset names to download; if omitted, download all. "
             "Options include: mawps (full MAWPS), " + ", ".join(DATASET_CONFIGS.keys()),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if dataset directory already exists.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Only list supported datasets and exit.",
    )
    args = parser.parse_args()

    if args.list:
        print("Supported datasets (as used in the paper):")
        print("  [virtual] mawps: full MAWPS suite (= addsub + multiarith + singleop + singleeq)")
        for name, cfg in DATASET_CONFIGS.items():
            print(f"  {name}: {cfg['paper']}")
        return

    data_dir = Path(args.data_dir)
    names = args.datasets if args.datasets else list(DATASET_CONFIGS.keys())
    # Expand the virtual entry 'mawps' into all MAWPS subsets
    expanded = []
    for n in names:
        if n == "mawps":
            expanded.extend(MAWPS_SUBSETS)
        else:
            expanded.append(n)
    names = expanded
    failed = []
    for name in names:
        if name not in DATASET_CONFIGS:
            print(f"Unknown dataset: {name}")
            failed.append(name)
            continue
        ok = download_one(name, DATASET_CONFIGS[name], data_dir, args.force)
        if not ok:
            failed.append(name)

    print("\n" + "=" * 50)
    if failed:
        print(f"Some datasets failed to download: {failed}")
    else:
        print("All datasets downloaded successfully. Saved under:", data_dir.absolute())


if __name__ == "__main__":
    main()
