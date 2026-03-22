# Self-Consistency Reproduction Experiment Report

## 1. Project and Conversation Summary

### 1.1 Project Goal

Based on **Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models", ICLR 2023**, we reproduce the CoT and Self-Consistency experiments using contemporary API-available models (Together.ai), and compare the performance of different models and methods under a **cost-constrained** setting.

### 1.2 Main Discussions and Implementation Summary

| Topic | Content |
|------|---------|
| **Cost and Sampling** | Total number of questions controlled around 1388 (later set to 1100), with at least 100 questions per subset. We fix the question set via sampling so that different models answer **the same batch of questions**. |
| **Number of Paths** | The paper uses 40 Self-Consistency paths per question. Due to budget constraints, we use **10 paths/question** (1 CoT + 9 SC), i.e., `n=9`. |
| **Resume / Checkpointing** | Implemented checkpointing: results are appended line by line to jsonl; re-running the same command resumes from unfinished questions; when 402 (quota exceeded) occurs we **stop immediately** and do not mark unfinished questions as skipped, so after topping up the quota we can rerun the same command and resume. |
| **Result Organization** | Results are written to `results/runs/<provider>_<model>_n9_m<total>/`. Each run automatically generates `summary_cot.txt` and `summary_self-consistency.txt` to avoid overwriting between runs. |
| **Prompts and Formatting** | To adapt to **chat models**, we add dataset-specific system prompts (arithmetic / multiple-choice / yes-no) and constrain the final format (e.g., "The answer is N." / "The answer is (x)." / "So the answer is yes/no."). Few-shot examples follow the formats in Appendix A.3 of the paper and in Wei et al. We also require concise reasoning and no LaTeX. |
| **Answer Parsing** | We improved `extract_final_answer` and `normalize_answer` to correctly parse decimals (e.g., 0.375), multiple-choice answers like (a)(b)(c), and yes/no questions. |
| **Parallelism and Errors** | Use 12-way concurrency with dynamic allocation over samples. For transient errors such as 503/429 we use exponential backoff and retry. For 402/401 we treat them as fatal errors and terminate the entire run. |
| **AQuA** | Due to formatting and truncation issues, the AQuA dataset is **removed** from both experiments and code. |
| **Resume Logic** | Fixed a bug where checkpoint recovery used `cursor = max(idx)+1`, which wrongly treated “skipped in the middle” questions as finished. Now upon resume we **fix cursor at 0** and rely on the `attempted` set to skip completed questions and redo the missing ones. |
| **--retry_skipped** | Added an option to clear historical skipped entries so that, after topping up quota or fixing the API, we can easily reattempt questions that were previously marked as skipped due to errors. |

---

## 2. Methods: Chain-of-Thought Prompting and Self-Consistency

### 2.1 Chain-of-Thought (CoT) Prompting

**What it is.**  
Chain-of-Thought prompting (Wei et al., 2022) is a few-shot prompting technique that elicits *step-by-step reasoning* from a language model before it produces a final answer. Instead of directly asking "What is the answer?", each few-shot exemplar shows a question followed by an explicit reasoning chain and then the answer. The model learns from these demonstrations to generate its own intermediate reasoning steps for new questions.

A typical arithmetic exemplar looks like:

```
Q: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops.
   How many lollipops did Jason give to Denny?
A: Jason had 20 lollipops. Since he only has 12 now, he must have given the rest to Denny.
   The number of lollipops he has given to Denny must have been 20 - 12 = 8 lollipops.
   The answer is 8.
```

The key insight is that surfacing the intermediate reasoning steps dramatically improves accuracy on tasks that require multi-step inference—arithmetic, commonsense reasoning, symbolic logic, etc.

**How we implement CoT.**  
In our codebase, all few-shot exemplars are stored in `cot_prompting.py` and taken verbatim from the paper's Appendix A.3:

- **Arithmetic tasks** (GSM8K, SVAMP, MAWPS subsets, ASDiv): 8 exemplars from Table 17. Each exemplar ends with `"The answer is N."`. The prompt is assembled as:
  ```
  <8 exemplars>

  Q: <new question>
  A:
  ```
- **ARC-Easy / ARC-Challenge** (science MCQ): 4 exemplars from Table 15, ending with `"The answer is (x)."`.
- **CommonsenseQA** (commonsense MCQ): 7 exemplars following Wei et al. format, with `"Answer Choices: (a) … (b) …"` and ending `"So the answer is (x)."`.
- **StrategyQA** (yes/no): 6 exemplars following Wei et al. format, ending `"So the answer is yes/no."`.

At inference time, `run_cot_once()` in `self_consistency.py` calls the LLM with **temperature = 0** (greedy / deterministic decoding) and `n = 1` to produce a single reasoning path. The stop sequence `"\nQ:"` is used to prevent the model from generating additional fake exemplars beyond the current question.

**Adapting to chat models.**  
The original paper used completion-style models (GPT-3 text-davinci, PaLM) that receive raw text. Our models (Llama, Qwen via Together.ai) are *chat models* that use a system/user/assistant turn structure. We therefore prepend a dataset-specific **system prompt** that constrains the output format, for example:

> *"You are a math problem solver. Keep your reasoning concise (2–4 sentences). Use plain arithmetic, not LaTeX. Always end with 'The answer is N.' where N is a number."*

This ensures the chat model still follows the few-shot CoT format rather than drifting into conversational answers.

---

### 2.2 Self-Consistency

**What it is.**  
Self-Consistency (Wang et al., 2023) is a decoding strategy that builds on top of Chain-of-Thought prompting. Instead of decoding a single reasoning path greedily (as standard CoT does), it:

1. Samples **multiple** diverse reasoning paths from the model using a higher temperature.
2. Extracts the final answer from each path.
3. Takes a **majority vote** over all extracted answers.

The intuition is that although any single reasoning path may make an error, different paths often arrive at the correct answer via different routes, and the most common answer across paths is more likely to be correct. Formally, given a question *x* and *k* sampled outputs (reasoning chain + answer) \((r_1, a_1), \ldots, (r_k, a_k)\), Self-Consistency selects:

\[
\hat{a} = \arg\max_{a} \sum_{i=1}^{k} \mathbf{1}[a_i = a]
\]

**Crucially, Self-Consistency uses the exact same CoT few-shot prompt as standard CoT**—no additional prompt engineering is required. The only difference is in the decoding strategy.

**How we implement Self-Consistency.**  
In `self_consistency.py`, the function `run_self_consistency()` accepts the same `prompt` string that CoT uses, but calls the LLM with:

- `temperature = 0.7` — high enough to produce diverse reasoning paths.
- `n = 9` (our budget-constrained setting; the paper uses 40) — number of independent samples drawn per question.

```python
def run_self_consistency(llm, prompt, num_samples=9, temperature=0.7, ...):
    outputs = llm.generate(prompt, n=num_samples, temperature=temperature, ...)
    answers = [extract_final_answer(t) for t in outputs]
    non_empty = [a for a in answers if a.strip()]
    counter = Counter(non_empty)
    best_ans, _ = max(counter.items(), key=lambda kv: (kv[1], kv[0]))
    return outputs, best_ans
```

Key implementation details:

- **Answer extraction** (`extract_final_answer`): We first truncate each output at the next `"\nQ:"` to avoid few-shot bleed-through. We then search for the last occurrence of `"The answer is X"` (regex), with fallbacks to `"Answer: X"` → last `"= <number>"` expression → last non-empty line. This is consistent with the extraction procedure described in the paper (footnote 1, p. 3).
- **Answer normalization** (`normalize_answer`): Before voting, answers are normalized to handle equivalent representations—e.g., `"(a)"` → `"a"`, `"1,000"` → `"1000"`, `"0.375"` stripped of trailing punctuation, `"yes"` / `"no"` lowercased.
- **Empty-path filtering**: Generations that produce an empty extracted answer (due to API truncation or format failure) are excluded from the vote so they do not artificially inflate a blank majority.
- **Tie-breaking**: When two or more answers share the highest vote count, we pick the lexicographically smallest one (a deterministic and reproducible rule).

**Comparison with standard CoT.**

| Aspect | Chain-of-Thought (CoT) | Self-Consistency (SC) |
|--------|------------------------|----------------------|
| Prompt | Few-shot CoT exemplars | **Same** few-shot CoT exemplars |
| Decoding | Temperature = 0, greedy | Temperature = 0.7, sampled |
| Paths per question | 1 | 9 (paper: 40) |
| Final answer | Directly extracted from the single output | Majority vote over 9 extracted answers |
| API calls per question | 1 | 9 |
| Cost | Baseline | ~9× baseline |

---

### 2.3 Output Format Control and Answer Extraction

Two engineering challenges arise when evaluating LLMs on reasoning benchmarks: (1) making the model reliably place the final answer in a **predictable location**, and (2) **extracting** that answer from what may be a long, free-form generated text. This section explains how we handle both.

#### 2.3.1 Output Format Control — "The answer is …"

**Why it is needed.**  
Language models, especially chat models, tend to produce verbose and varied outputs. Without explicit constraints, the same question might get answers like *"So the result is 8"*, *"Therefore, Jason gave 8 lollipops"*, or *"8"*—all correct, but impossible to parse with a single rule. Evaluation code needs a consistent, machine-readable signal.

**Two-layer format enforcement.**  
We use two complementary mechanisms to guide the model toward a fixed ending pattern:

*Layer 1 — Few-shot exemplars as implicit format demonstrations.*  
Every exemplar in the prompt already ends with the target pattern:
- Arithmetic: `"The answer is 8."`
- Science MCQ (ARC): `"The answer is (a)."`
- Commonsense MCQ (CommonsenseQA): `"So the answer is (e)."`
- Yes/No (StrategyQA): `"So the answer is yes."`

Because the model sees 4–8 consecutive examples all ending the same way, it learns by imitation to terminate its own output with the same phrase. This is the format guidance mechanism used in the original paper.

*Layer 2 — System prompt as explicit format instruction (chat models only).*  
The original paper's models (GPT-3 text-davinci, PaLM) are completion models that naturally continue the few-shot pattern. Chat models (Llama, Qwen) have been fine-tuned to follow instructions and converse, which can cause them to deviate from the few-shot pattern—e.g., restating the question, adding caveats, or using markdown. We therefore add a **dataset-specific system prompt** that explicitly mandates the format:

| Task type | System prompt ending requirement |
|-----------|----------------------------------|
| Arithmetic | `"Always end with 'The answer is N.' where N is a single number."` |
| MCQ | `"Always end with 'The answer is (x).' where x is a single lowercase letter."` |
| Yes/No | `"Always end with 'So the answer is yes.' or 'So the answer is no.'"` |

We also add constraints such as `"Use plain arithmetic, not LaTeX"` and `"Keep your reasoning concise (2–4 sentences)"` to prevent the model from producing outputs that confuse the parser (e.g., `\frac{8}{1}` instead of `8`).

**Stop sequence.**  
We pass `stop=["\nQ:"]` to the API. If the model begins to generate a new question (hallucinating the next few-shot example), generation is cut off immediately. This prevents the parser from accidentally treating a fabricated exemplar's answer as the true answer.

---

#### 2.3.2 Answer Extraction — Parsing the Final Answer from Generated Text

Even with format constraints, the model's output is a multi-sentence text and the answer must be located and cleaned before it can be compared to the gold label. The function `extract_final_answer()` in `self_consistency.py` implements a **cascading extraction pipeline**:

**Step 1 — Truncate at the next `"\nQ:"`.**  
If the stop sequence did not fire (e.g., when using APIs that ignore stop tokens), we manually cut the output at the first `"\nQ:"` occurrence. This prevents a fabricated second question's answer from overwriting the real one.

**Step 2 — Search for the last `"The answer is X"` (primary pattern).**  
We apply the regex:
```
[Tt]he\s+(?:correct\s+)?answer\s+is\s*:?\s*(.+?)\.?\s*$
```
and take the **last** match in the text rather than the first. This is deliberate: a model might refer to an intermediate value as "the answer" mid-reasoning (e.g., "…so the answer to the first part is 3…"), and the true final answer always appears at the very end.

**Step 3 — Fallback to `"Answer: X"`.**  
Some models use a colon form (`"Answer: 8"`) instead of the target phrase. The regex `\b[Aa]nswer\s*:\s*(.+?)\.?\s*$` catches this variant.

**Step 4 — Fallback to the last `"= <number>"` expression.**  
For arithmetic tasks where the model writes a chain of equalities (`"62 - 35 = 27"`), we extract the last numeric result via `=\s*(-?\d+(?:[.,]\d+)?)`. This handles cases where the model forgot to write the closing phrase entirely.

**Step 5 — Last resort: final non-empty line.**  
If none of the above patterns match, we take the last non-empty line of the output as the answer. This is a noisy fallback but avoids marking the example as unanswerable.

**Post-extraction normalization.**  
Before the extracted string is compared against the gold label or used in a majority vote, we apply several normalization rules:

| Raw extracted | After normalization | Reason |
|---------------|---------------------|--------|
| `(a)` | `a` | Strip wrapping parentheses for MCQ |
| `1,000` | `1000` | Remove thousands separator |
| `19766.0` | `19766` | Strip trailing `.0` from floats |
| `0.375,` | `0.375` | Strip trailing punctuation |
| `YES` / `Yes` | `yes` | Lowercase for yes/no comparison |
| `**8**` | `8` | Strip markdown bold markers |

This pipeline is consistent with the extraction procedure described in the original paper (footnote 1, p. 3): *"We take the generated output until the start of the next question … and then take the last number that appears in each solution."* We extend this with the MCQ and yes/no patterns not covered in the paper's footnote.

---

## 3. Modifications Relative to the Original Paper

### 3.1 Number of Paths and Scale

| Item | In Paper | In This Experiment |
|------|----------|---------------------|
| Self-Consistency paths per question | 40 paths/question | **9 paths/question** (1 CoT + 9 SC, 10 paths total per question) |
| Total evaluation samples | Full test/val of each dataset | **Total 1100 questions**, at least 100 questions per subset, allocated proportionally |
| Reason | Target best performance | **Limited budget**; focus on comparing CoT vs SC trend within a reasonable cost |

### 3.2 Prompts and API Interface

- **In the paper**: Designed for **completion models** (e.g., GPT-3 text-davinci, PaLM), pure few-shot, no system instructions.
- **In this experiment**: We use **chat models** (Llama, Qwen, etc.), which require explicit constraints on output format. Therefore:
  - **Arithmetic**: system prompt requires “Keep your reasoning concise (2-4 sentences). Use plain arithmetic … Always end with 'The answer is N.'”
  - **Multiple-choice (CommonsenseQA, ARC)**: require “The answer is (x).” where x is a lowercase a/b/c/d/e consistent with the options.
  - **StrategyQA**: require “So the answer is yes.” / “So the answer is no.”
  - Few-shot examples follow **Table 17 (arithmetic, 8 examples)** and **Table 15 (ARC, 4 examples)** in the paper, as well as the **Wei et al. formats** (for CommonsenseQA and StrategyQA). Multiple-choice questions use a unified format “Answer Choices: (a) … (b) …” for easier parsing.

### 3.3 Datasets

- **AQuA removed**: Due to overly long outputs, LaTeX, and truncation issues that created many empty paths and parsing failures, we completely removed AQuA from evaluation and code.
- **Others**: GSM8K, SVAMP, MultiArith, AddSub, SingleOp, SingleQ, ASDiv, CommonsenseQA, StrategyQA, ARC-Challenge, ARC-Easy, consistent with the paper (except AQuA).
- **MAWPS datasets** (Koncel-Kedziorski et al., 2016): **AddSub, MultiArith, SingleOp, SingleQ** are all subsets of the MAWPS benchmark. **SVAMP** (Patel et al., 2021) and **ASDiv** (Miao et al., 2020) are separate, independent datasets.

### 3.4 Other Implementation Details

- **max_tokens**: Around 128 in the paper; we set it to **2048** to accommodate longer reasoning in chat models.
- **Decoding**: CoT uses temperature=0; Self-Consistency uses temperature=0.7, same as in the paper.
- **Answer aggregation**: SC uses majority vote. Answer extraction supports patterns like “The answer is …” / “… answer is …” and normalizes decimals, options, and yes/no.

---

## 4. Main Results in the Original Paper (For Reference)

The paper reports CoT vs Self-Consistency comparisons on **GPT-3** and **PaLM**, with typical gains often cited as:

- **GSM8K**: Self-Consistency improves over CoT by about **+17.9%**
- **SVAMP**: about **+11.0%**
- **StrategyQA**: about **+6.4%**
- **ARC-Challenge**: about **+3.9%**
- **AQuA**: about **+12.2%** (we do not evaluate AQuA in this experiment)

**Table 1** in the paper (arithmetic) lists AddSub | MultiArith | ASDiv | SVAMP | GSM8K, with one CoT row and one Self-Consistency row.  
**Table 2** (commonsense/science) lists CSQA | StrategyQA | ARC-e | ARC-c, again comparing CoT and Self-Consistency.

At that time, the base performance of models on math and reasoning tasks was relatively low, so Self-Consistency with multi-path voting brought **substantial** accuracy improvements.

In **Table 1** (arithmetic), the column order is **AddSub | MultiArith | ASDiv | SVAMP | GSM8K**; in **Table 2** (commonsense), the column order is **CSQA | StrategyQA | ARC-e | ARC-c**. The tables below follow the same format as the paper-style tables produced by our experiment scripts.

---

## 5. Our Experimental Results (Tables in the Same Format as the Paper)

The following results are taken from the `summary_*.txt` files in three run directories. The model and scale settings are the same: **planned total of 1100 questions**, 100 per subset (ARC-Challenge has one case of 99/100 due to a single unfinished question). Methods evaluated are **cot** and **self-consistency** (n=9).

> **Dataset grouping note**: In the arithmetic table, **AddSub** and **MultiArith** are subsets of the **MAWPS** benchmark (Koncel-Kedziorski et al., 2016). **SVAMP** (Patel et al., 2021) and **ASDiv** (Miao et al., 2020) are independent datasets. **SingleOp** and **SingleQ** (also from MAWPS) are evaluated in this experiment but are not displayed in this paper-format table. **GSM8K** is a standalone grade-school math benchmark (Cobbe et al., 2021).

### 5.1 Meta-Llama-3.1-8B-Instruct-Turbo

**Table 1 — Arithmetic reasoning**

| Method | AddSub *(MAWPS)* | MultiArith *(MAWPS)* | ASDiv | SVAMP | GSM8K |
|--------|--------|------------|-------|-------|-------|
| Meta-Llama-3.1-8B-Instruct-Turbo cot | 77.0 | 100.0 | 98.0 | 90.0 | 84.0 |
| Meta-Llama-3.1-8B-Instruct-Turbo self-consistency | 75.0 | 100.0 | 98.0 | 96.0 | 86.0 |

**Table 2 — Commonsense reasoning**

| Method | CSQA | StrategyQA | ARC-e | ARC-c |
|--------|------|------------|-------|-------|
| Meta-Llama-3.1-8B-Instruct-Turbo cot | 75.0 | 77.0 | 87.0 | 89.0 |
| Meta-Llama-3.1-8B-Instruct-Turbo self-consistency | 79.0 | 76.0 | 90.0 | 89.0 |

**Overall**: CoT 88.27% (971/1100); Self-Consistency 89.45% (984/1100), **+1.18%**.

---

### 5.2 Qwen2.5-7B-Instruct-Turbo

**Table 1 — Arithmetic reasoning**

| Method | AddSub *(MAWPS)* | MultiArith *(MAWPS)* | ASDiv | SVAMP | GSM8K |
|--------|--------|------------|-------|-------|-------|
| Qwen2.5-7B-Instruct-Turbo cot | 93.0 | 100.0 | 99.0 | 94.0 | 89.0 |
| Qwen2.5-7B-Instruct-Turbo self-consistency | 92.0 | 100.0 | 99.0 | 95.0 | 93.0 |

**Table 2 — Commonsense reasoning**

| Method | CSQA | StrategyQA | ARC-e | ARC-c |
|--------|------|------------|-------|-------|
| Qwen2.5-7B-Instruct-Turbo cot | 87.0 | 75.0 | 94.0 | 89.9 |
| Qwen2.5-7B-Instruct-Turbo self-consistency | 85.0 | 77.0 | 95.0 | 88.0 |

**Overall**: CoT 92.45% (1016/1099, 1 unfinished question); Self-Consistency 92.73% (1020/1100), **+0.28%**.

---

### 5.3 Qwen3-235B-A22B-Instruct-2507-tput

**Table 1 — Arithmetic reasoning**

| Method | AddSub *(MAWPS)* | MultiArith *(MAWPS)* | ASDiv | SVAMP | GSM8K |
|--------|--------|------------|-------|-------|-------|
| Qwen3-235B-A22B-Instruct-2507-tput cot | 93.0 | 100.0 | 98.0 | 98.0 | 97.0 |
| Qwen3-235B-A22B-Instruct-2507-tput self-consistency | 93.0 | 100.0 | 99.0 | 98.0 | 97.0 |

**Table 2 — Commonsense reasoning**

| Method | CSQA | StrategyQA | ARC-e | ARC-c |
|--------|------|------------|-------|-------|
| Qwen3-235B-A22B-Instruct-2507-tput cot | 89.0 | 83.0 | 96.0 | 96.0 |
| Qwen3-235B-A22B-Instruct-2507-tput self-consistency | 89.0 | 84.0 | 97.0 | 96.0 |

**Overall**: CoT 95.45% (1050/1100); Self-Consistency 95.73% (1053/1100), **+0.28%**.

---

## 6. Summary Across the Three Models (Overall Accuracy)

| Model | CoT Accuracy | Self-Consistency Accuracy | SC Gain over CoT |
|-------|--------------|---------------------------|------------------|
| Meta-Llama-3.1-8B-Instruct-Turbo | 88.27% | 89.45% | **+1.18%** |
| Qwen2.5-7B-Instruct-Turbo | 92.45% | 92.73% | **+0.28%** |
| Qwen3-235B-A22B-Instruct-2507-tput | 95.45% | 95.73% | **+0.28%** |

**Brief comparison of the three models**: The three models differ in scale and positioning. **Meta-Llama-3.1-8B-Instruct-Turbo** has 8B parameters. **Qwen2.5-7B-Instruct-Turbo** has 7B parameters and slightly outperforms Llama 8B overall on arithmetic and commonsense subsets. **Qwen3-235B-A22B-Instruct-2507-tput** is a 235B-scale large model whose parameter count is far larger than the other two, achieving the highest overall accuracy (95%+) under both CoT and Self-Consistency in our experiments. Thus, from 8B → 7B (same order of magnitude) → 235B (much larger), we obtain a capability gradient from weaker to stronger models, which is useful for observing differences in SC gains across model strengths.

---

## 7. Conclusions and Discussion

1. **Paper Era vs Current Models**  
   When the paper was published (ICLR 2023), it mainly used models like **GPT-3 and PaLM**, whose baseline accuracy on math and multi-step reasoning tasks was relatively low. **Self-Consistency** with multiple samples and majority voting provided **large** gains (e.g., about +17.9% on GSM8K and +11% on SVAMP).

2. **Very Small Gains in Our Experiments**  
   On **Llama 3.1 8B, Qwen2.5 7B, and Qwen3 235B**, the one-path CoT accuracy is already high (88%–95%). With **n=9** Self-Consistency, the overall gain is only **about 0.3%–1.2%**, and for some subsets SC slightly underperforms CoT (e.g., AddSub and CSQA for Qwen2.5), which is within normal fluctuation.

3. **Possible Reasons**  
   - **Model capability**: Current models are much stronger at math and reasoning; single-path CoT is already quite stable, so the marginal benefit of multi-path voting is small.  
   - **Number of paths**: To control cost, we used only **9 SC paths**, while the paper used 40. More paths might yield slightly larger gains, but with a high baseline we still expect limited improvements.  
   - **Tasks and data**: On relatively “easy” subsets (e.g., MultiArith and SingleOp, which often reach 100%), there is little room for SC to improve.

4. **Weaker Models Benefit More from Self-Consistency**  
   Among the three models in our experiment, **Meta-Llama-3.1-8B-Instruct-Turbo** has the lowest overall accuracy (CoT 88.27%), and Self-Consistency brings the most noticeable gain (**+1.18%**). Qwen2.5 7B and Qwen3 235B have higher baselines, and SC gains are only about **+0.28%**. Combined with the original paper’s results on GPT-3 and PaLM, where weaker models with lower baselines saw double-digit improvements from Self-Consistency, we can summarize: **Self-Consistency tends to provide larger gains for relatively weaker models**. As models become stronger and single-path CoT reasoning stabilizes, the marginal benefit of multi-path voting diminishes.

5. **Summary**  
   Under a **limited budget**, this reproduction completes a CoT vs Self-Consistency comparison in the same table format as the original paper, with a fixed question set and robust checkpointing and error handling. The experiments show that **for modern strong models, using 10-path Self-Consistency brings only minor gains in overall accuracy**. This is consistent with the intuition that **in the earlier era with weaker models, SC brought large gains, while with today’s stronger models its gains are marginal**, indicating that the effectiveness of SC is closely related to model capability and baseline accuracy—**weaker models benefit more from Self-Consistency**.

---

## 8. Location of Result Files

- **Llama 3.1 8B**: `results/runs/together_meta-llama-Meta-Llama-3.1-8B-Instruct-Turbo_n9_m1100/`
- **Qwen2.5 7B**: `results/runs/together_Qwen-Qwen2.5-7B-Instruct-Turbo_n9_m1100/`
- **Qwen3 235B**: `results/runs/together_Qwen-Qwen3-235B-A22B-Instruct-2507-tput_n9_m1100/`

Each directory contains:  
- `summary_cot.txt` / `summary_self-consistency.txt` (same content as the tables above)  
- Dataset-level `*_cot_*.jsonl` and `*_self-consistency_*.jsonl` files (including `pred`, `gold`, `raw/paths`, etc.).

