#!/usr/bin/env python3
"""
Roughly estimate the cost (in USD) of running Self-Consistency
(40 sampled CoT paths) over all datasets using Together.ai models.

Prices (from the Together console, $ per 1M tokens):
- MiniMax M2.5 FP4: input $0.30, output $1.20
- Kimi K2.5:        input $0.50, output $2.80
- Meta Llama 3 8B Instruct Lite: $0.10 (input/output same price)
- Qwen3.5 9B FP8:   input $0.10, output $0.15
"""

# Evaluation set sizes for each dataset
EVAL_SIZES = {
    "gsm8k": 1319,           # test
    "svamp": 300,            # test
    "multiarith": 180,       # test
    "addsub": 109,           # test
    "singleop": 159,         # test
    "singleq": 109,          # test
    "asdiv": 2305,           # validation
    "commonsense_qa": 1221,   # validation
    "strategyqa": 687,       # test
    "arc_challenge": 1172,   # test
    "arc_easy": 2376,        # test
}

# Per-example call and token assumptions (following the paper)
COT_CALLS_PER_EXAMPLE = 1
SC_CALLS_PER_EXAMPLE = 40   # 论文主实验 40 条路径
NUM_SC_PATHS_LITE = 9       # 精简方案：1 CoT + 9 SC = 10 条路径/题
PROMPT_TOKENS_PER_CALL = 800   # few-shot + 题目，约 800
OUTPUT_TOKENS_PER_CALL = 200   # 一条 CoT 回复约 200

PRICES = {
    "MiniMaxAI/MiniMax-M2.5": (0.30, 1.20),   # input, output $/M
    "moonshotai/Kimi-K2.5": (0.50, 2.80),
    "meta-llama/Meta-Llama-3-8B-Instruct-Lite": (0.10, 0.10),  # 统一 $0.10/M
    "Qwen/Qwen3.5-9B": (0.10, 0.15),          # FP8, 输入 $0.10 输出 $0.15
}


def main():
    total_examples = sum(EVAL_SIZES.values())
    calls_per_example = COT_CALLS_PER_EXAMPLE + SC_CALLS_PER_EXAMPLE  # 41

    total_input_tokens = total_examples * calls_per_example * PROMPT_TOKENS_PER_CALL
    total_output_tokens = total_examples * (
        COT_CALLS_PER_EXAMPLE * OUTPUT_TOKENS_PER_CALL
        + SC_CALLS_PER_EXAMPLE * OUTPUT_TOKENS_PER_CALL
    )

    print("=" * 60)
    print("Experiment scale (paper setting: CoT 1 + Self-Consistency 40 paths per question)")
    print("=" * 60)
    print(f"Total evaluation examples across datasets: {total_examples}")
    print(f"Calls per example: CoT {COT_CALLS_PER_EXAMPLE} + SC {SC_CALLS_PER_EXAMPLE} = {calls_per_example}")
    print(f"Assumed per-call tokens: input≈{PROMPT_TOKENS_PER_CALL}, output≈{OUTPUT_TOKENS_PER_CALL}")
    print()
    print("Evaluation set sizes by dataset:")
    for name, n in sorted(EVAL_SIZES.items(), key=lambda x: -x[1]):
        print(f"  {name}: {n}")
    print()
    print("Total token estimate (per model, all datasets):")
    print(f"  Input:  {total_input_tokens / 1e6:.2f} M")
    print(f"  Output: {total_output_tokens / 1e6:.2f} M")
    print()

    print("Cost estimate (per model, full evaluation):")
    print("-" * 60)
    total_usd = 0
    for model_name, (in_p, out_p) in PRICES.items():
        cost_in = total_input_tokens / 1e6 * in_p
        cost_out = total_output_tokens / 1e6 * out_p
        cost = cost_in + cost_out
        total_usd += cost
        print(f"  {model_name}")
        print(f"    input:  {total_input_tokens/1e6:.2f}M × ${in_p} = ${cost_in:.2f}")
        print(f"    output: {total_output_tokens/1e6:.2f}M × ${out_p} = ${cost_out:.2f}")
        print(f"    total:  ${cost:.2f}")
        print()
    print("-" * 60)
    print(f"  Sum over all listed models: ≈ ${total_usd:.2f} USD")
    print()
    print("Notes: If you reduce the number of SC paths (e.g., 20) or run on a subset of datasets,")
    print("       the cost scales approximately linearly. Actual token counts are determined by")
    print("       the API responses; this script provides only a rough magnitude estimate.")

    # ---------- Main practical plan: MiniMax M2.5 + Kimi K2.5, 10 paths/question, $20 budget ----------
    paths_lite = COT_CALLS_PER_EXAMPLE + NUM_SC_PATHS_LITE  # 10
    input_lite = total_examples * paths_lite * PROMPT_TOKENS_PER_CALL
    output_lite = total_examples * paths_lite * OUTPUT_TOKENS_PER_CALL
    BUDGET_20 = 20.0
    models_20 = ["MiniMaxAI/MiniMax-M2.5", "moonshotai/Kimi-K2.5"]
    cost_per_model = {}
    for model_name in models_20:
        in_p, out_p = PRICES[model_name]
        cost_per_model[model_name] = (input_lite / 1e6 * in_p) + (output_lite / 1e6 * out_p)
    total_both = sum(cost_per_model[m] for m in models_20)
    scale_20 = BUDGET_20 / total_both if total_both > 0 else 0
    n_examples_20 = int(total_examples * scale_20)

    print()
    print("=" * 60)
    print("  [Recommended pair] MiniMax M2.5 + Kimi K2.5")
    print("  10 paths/question (1 CoT + 9 SC), budget ≈ $20")
    print("=" * 60)
    print(f"  Models: MiniMaxAI/MiniMax-M2.5 ($0.30/$1.20), moonshotai/Kimi-K2.5 ($0.50/$2.80)")
    print(f"  Paths per question: 1 CoT + {NUM_SC_PATHS_LITE} SC = {paths_lite}")
    print(f"  If you ran all {total_examples} examples, both models together would cost ≈ ${total_both:.2f}")
    print()
    print(f"  Under a ${BUDGET_20} budget:")
    print(f"    Sample ratio: {100*scale_20:.1f}% of all examples")
    print(f"    Suggested number of examples: {n_examples_20} (each model uses the same subset)")
    print(f"    Suggested CLI flags: --num_samples {NUM_SC_PATHS_LITE} --max_examples {n_examples_20}")
    print()
    for model_name in models_20:
        c = cost_per_model[model_name]
        c_sampled = c * scale_20
        print(f"    {model_name}: full ≈ ${c:.2f} → sampled ≈ ${c_sampled:.2f}")
    print(f"    Combined sampled cost ≈ ${total_both * scale_20:.2f}")


if __name__ == "__main__":
    main()
