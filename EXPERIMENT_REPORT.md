# Self-Consistency 复现实验报告

## 1. 项目与对话总结

### 1.1 项目目标

在 **Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models", ICLR 2023** 的基础上，使用当代 API 可用模型（Together.ai）复现 CoT 与 Self-Consistency 实验，并在**成本可控**的前提下对比不同模型、不同方法的表现。

### 1.2 主要对话与实现内容摘要

| 主题 | 内容 |
|------|------|
| **成本与抽样** | 将总样本数控制在约 1388（后定为 1100），各子集至少 100 题；通过抽样方案固定题目集合，保证不同模型做**同一批题**。 |
| **路径数** | 论文为 40 条 Self-Consistency 路径；因成本限制改为 **10 条路径/题**（1 条 CoT + 9 条 SC），即 `n=9`。 |
| **断点续跑** | 实现 checkpoint：结果按行追加写入 jsonl；重新运行同一命令从未完成处恢复；遇 402 额度耗尽时**立即停止**、不把未完成题标为 skipped，充值后直接重跑即可续跑。 |
| **结果组织** | 结果写入 `results/runs/<provider>_<model>_n9_m<total>/`；每 run 自动生成 `summary_cot.txt` 与 `summary_self-consistency.txt`，避免互相覆盖。 |
| **提示与格式** | 为适配 **chat 模型**，增加数据集别 system prompt（算术 / 选择题 / 是非题），约束结尾格式（"The answer is N." / "The answer is (x)." / "So the answer is yes/no."）；few-shot 与论文 Appendix A.3 及 Wei et al. 格式对齐；要求简洁、不用 LaTeX。 |
| **答案解析** | 改进 `extract_final_answer` 与 `normalize_answer`，正确解析小数（如 0.375）、选择题 (a)(b)(c)、是非题等。 |
| **并行与错误** | 使用 12 路并发、按样本动态分配；对 503/429 等瞬时错误指数退避重试；402/401 视为致命错误并终止整次运行。 |
| **AQuA** | 因格式与截断问题从实验与代码中**移除** AQuA 数据集。 |
| **Resume 逻辑** | 修复 checkpoint 恢复时 `cursor` 使用 `max(idx)+1` 导致"中间未做题"被误判为已做完的问题：恢复时 **cursor 固定为 0**，靠 `attempted` 集合跳过已做、补做未做。 |
| **--retry_skipped** | 提供选项清除历史 skipped 条目，便于在充值或修好 API 后重新尝试曾因错误被标 skip 的题目。 |

---

## 2. 方法介绍：Chain-of-Thought 与 Self-Consistency

### 2.1 Chain-of-Thought（CoT）提示

**方法概述**  
Chain-of-Thought 提示（Wei et al., 2022）是一种 few-shot 提示技术，通过在每个示例中展示**逐步推理过程**来引导语言模型在给出最终答案前先生成中间推理链。与直接问"答案是什么"不同，每条 few-shot 示例均包含问题、推理步骤和最终答案三部分，模型从这些示例中学习，对新问题生成自己的推理步骤。

一个典型的算术示例如下：

```
Q: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops.
   How many lollipops did Jason give to Denny?
A: Jason had 20 lollipops. Since he only has 12 now, he must have given the rest to Denny.
   The number of lollipops he has given to Denny must have been 20 - 12 = 8 lollipops.
   The answer is 8.
```

核心思想是：将中间推理步骤显式呈现，能够显著提升需要多步推理的任务（算术、常识推理、符号逻辑等）的准确率。

**本实验中的 CoT 实现**  
所有 few-shot 示例保存在 `cot_prompting.py` 中，逐字取自论文 Appendix A.3：

- **算术类任务**（GSM8K、SVAMP、MAWPS 子集、ASDiv）：使用 Table 17 中的 8 条示例，每条以 `"The answer is N."` 结尾。Prompt 格式为：
  ```
  <8 条示例>

  Q: <新题目>
  A:
  ```
- **ARC-Easy / ARC-Challenge**（科学选择题）：使用 Table 15 中的 4 条示例，以 `"The answer is (x)."` 结尾。
- **CommonsenseQA**（常识选择题）：使用 Wei et al. 格式的 7 条示例，选项格式为 `"Answer Choices: (a) … (b) …"`，以 `"So the answer is (x)."` 结尾。
- **StrategyQA**（是非题）：使用 Wei et al. 格式的 6 条示例，以 `"So the answer is yes/no."` 结尾。

推理时，`self_consistency.py` 中的 `run_cot_once()` 以 **temperature=0**（贪心/确定性解码）、`n=1` 调用 LLM，产生单条推理路径。设置 stop sequence 为 `"\nQ:"`，防止模型在当前问题之外继续生成伪造的 few-shot 样例。

**适配 chat 模型**  
原论文使用 completion 风格模型（GPT-3 text-davinci、PaLM），直接接收纯文本输入。本实验的模型（Llama、Qwen，通过 Together.ai 调用）为 *chat 模型*，使用 system/user/assistant 对话结构。因此，我们在每次调用前加入数据集专属的 **system prompt** 来约束输出格式，例如：

> *"You are a math problem solver. Keep your reasoning concise (2–4 sentences). Use plain arithmetic, not LaTeX. Always end with 'The answer is N.' where N is a number."*

这确保 chat 模型仍遵循 few-shot CoT 格式，而不会偏向对话式回答风格。

---

### 2.2 Self-Consistency

**方法概述**  
Self-Consistency（Wang et al., 2023）是一种建立在 Chain-of-Thought 基础上的**解码策略**。与标准 CoT 贪心解码单条路径不同，它：

1. 以较高温度从模型中**采样多条**不同的推理路径；
2. 从每条路径中提取最终答案；
3. 对所有提取到的答案做**多数投票**，选出最终结果。

其直觉是：尽管单条推理路径可能出错，但不同路径往往通过不同方式达到正确答案，票数最多的答案正确的概率更高。形式化地，给定问题 $x$ 及 $k$ 条采样输出（推理链 + 答案）$(r_1, a_1), \ldots, (r_k, a_k)$，Self-Consistency 选择：

$$\hat{a} = \arg\max_{a} \sum_{i=1}^{k} \mathbf{1}[a_i = a]$$

**关键点：Self-Consistency 使用与标准 CoT 完全相同的 few-shot prompt**，无需额外的提示工程，两者的唯一区别在于解码策略。

**本实验中的 Self-Consistency 实现**  
在 `self_consistency.py` 中，函数 `run_self_consistency()` 接收与 CoT 相同的 `prompt` 字符串，但以如下参数调用 LLM：

- `temperature = 0.7`——足够高以产生多样化的推理路径；
- `n = 9`（本实验因预算限制；论文使用 40）——每题独立采样的路径数。

```python
def run_self_consistency(llm, prompt, num_samples=9, temperature=0.7, ...):
    outputs = llm.generate(prompt, n=num_samples, temperature=temperature, ...)
    answers = [extract_final_answer(t) for t in outputs]
    non_empty = [a for a in answers if a.strip()]
    counter = Counter(non_empty)
    best_ans, _ = max(counter.items(), key=lambda kv: (kv[1], kv[0]))
    return outputs, best_ans
```

关键实现细节：

- **答案提取**（`extract_final_answer`）：先在 `"\nQ:"` 处截断输出，防止 few-shot 泄漏；再搜索最后一个 `"The answer is X"`（正则），fallback 顺序为 `"Answer: X"` → 最后一个 `"= <数字>"` 表达式 → 最后一行非空文本。与论文脚注 1（第 3 页）描述的提取流程一致。
- **答案归一化**（`normalize_answer`）：投票前对答案做等价归一化，例如 `"(a)"` → `"a"`，`"1,000"` → `"1000"`，`"0.375"` 去除尾部标点，`"yes"` / `"no"` 统一小写。
- **空路径过滤**：因 API 截断或格式错误导致答案为空的路径，不参与投票，避免空答案在多数中占优。
- **平票处理**：若两个或更多答案票数相同，取字典序最小的答案（确保结果可复现）。

**CoT 与 Self-Consistency 对比**

| 维度 | Chain-of-Thought（CoT） | Self-Consistency（SC） |
|------|------------------------|----------------------|
| Prompt | Few-shot CoT 示例 | **完全相同**的 few-shot CoT 示例 |
| 解码方式 | temperature=0，贪心 | temperature=0.7，采样 |
| 每题路径数 | 1 | 9（论文：40） |
| 最终答案 | 直接从单条输出中提取 | 对 9 条答案多数投票 |
| 每题 API 调用次数 | 1 | 9 |
| 成本 | 基准 | 约基准的 9 倍 |

---

### 2.3 输出格式控制与答案提取

在用 LLM 评测推理基准时，有两个工程难题：（1）让模型**稳定地**将最终答案放在一个可预测的位置；（2）从可能很长的自由格式输出中**提取**出那个答案。本节详细说明我们如何解决这两个问题。

#### 2.3.1 输出格式控制——"The answer is …"

**为什么需要它**  
语言模型，尤其是 chat 模型，输出往往冗长且格式多变。对同一道题，模型可能输出 *"So the result is 8"*、*"Therefore, Jason gave 8 lollipops"* 或仅仅 *"8"*——这些都是正确的，但无法用同一条规则解析。评测代码需要一个一致的、机器可读的信号。

**两层格式约束机制**

*第一层——Few-shot 示例作为隐式格式示范。*  
Prompt 中的每一条示例都以目标格式结尾：
- 算术题：`"The answer is 8."`
- 科学选择题（ARC）：`"The answer is (a)."`
- 常识选择题（CommonsenseQA）：`"So the answer is (e)."`
- 是非题（StrategyQA）：`"So the answer is yes."`

模型连续看到 4–8 条以同样格式结尾的示例后，会通过模仿学习，在自己的输出末尾也使用相同的句式。这是原论文采用的格式引导机制。

*第二层——System prompt 作为显式格式指令（仅限 chat 模型）。*  
原论文的模型（GPT-3 text-davinci、PaLM）是 completion 模型，天然延续 few-shot 格式。Chat 模型（Llama、Qwen）经过指令微调，可能偏离 few-shot 格式——例如重述问题、添加免责声明、或使用 markdown。因此我们额外加入**数据集专属 system prompt**，显式要求格式：

| 任务类型 | System prompt 结尾要求 |
|---------|----------------------|
| 算术题 | `"Always end with 'The answer is N.' where N is a single number."` |
| 选择题 | `"Always end with 'The answer is (x).' where x is a single lowercase letter."` |
| 是非题 | `"Always end with 'So the answer is yes.' or 'So the answer is no.'"` |

此外还添加了如 `"Use plain arithmetic, not LaTeX"` 和 `"Keep your reasoning concise (2–4 sentences)"` 等约束，防止模型输出使解析器混乱的格式（例如 `\frac{8}{1}` 而不是 `8`）。

**Stop sequence（停止序列）**  
我们向 API 传入 `stop=["\nQ:"]`。若模型开始生成新问题（幻觉出下一条 few-shot 示例），生成立即被截断，防止解析器误将伪造示例的答案当作真实答案。

---

#### 2.3.2 答案提取——从生成文本中解析最终答案

即使有格式约束，模型输出仍是多句话的文本，答案必须被定位并清洗后才能与标准答案对比。`self_consistency.py` 中的 `extract_final_answer()` 函数实现了一套**级联提取流水线**：

**第一步——在下一个 `"\nQ:"` 处截断。**  
若 stop sequence 未生效（例如某些 API 忽略停止词），我们手动在第一个 `"\nQ:"` 出现处截断输出，防止模型幻觉出的第二道题的答案覆盖真实答案。

**第二步——搜索最后一个 `"The answer is X"`（主模式）。**  
使用正则表达式：
```
[Tt]he\s+(?:correct\s+)?answer\s+is\s*:?\s*(.+?)\.?\s*$
```
并取文本中的**最后一个**匹配，而非第一个。这是刻意的设计：模型在推理中途可能提到"the answer to the first part is 3"之类的中间值，而真正的最终答案总出现在最末尾。

**第三步——Fallback 到 `"Answer: X"`。**  
部分模型使用冒号形式（`"Answer: 8"`），正则 `\b[Aa]nswer\s*:\s*(.+?)\.?\s*$` 捕捉这一变体。

**第四步——Fallback 到最后一个 `"= <数字>"` 表达式。**  
对于算术题，模型可能写出等式链（`"62 - 35 = 27"`），通过 `=\s*(-?\d+(?:[.,]\d+)?)` 提取最后一个数字结果。处理模型忘记写结束句的情况。

**第五步——兜底：最后一行非空文本。**  
若以上所有模式均未匹配，取输出的最后一行非空文本作为答案。这是噪声较高的兜底策略，但避免将该题标记为无法作答。

**提取后的归一化**  
在将提取结果与标准答案对比或用于多数投票之前，进行以下归一化：

| 原始提取值 | 归一化后 | 原因 |
|-----------|----------|------|
| `(a)` | `a` | 去掉选择题答案的括号 |
| `1,000` | `1000` | 去掉千位分隔符 |
| `19766.0` | `19766` | 去掉浮点数的 `.0` 后缀 |
| `0.375,` | `0.375` | 去掉尾部标点 |
| `YES` / `Yes` | `yes` | 统一小写，用于是非题比对 |
| `**8**` | `8` | 去掉 markdown 加粗标记 |

该流水线与原论文脚注 1（第 3 页）描述的提取流程一致：*"We take the generated output until the start of the next question … and then take the last number that appears in each solution."* 我们在此基础上扩展了选择题和是非题的提取模式，这些在论文脚注中未涉及。

---

## 3. 相对论文的修改说明

### 3.1 路径数与规模

| 项目 | 论文设置 | 本实验 |
|------|----------|--------|
| Self-Consistency 路径数 | 40 条/题 | **9 条/题**（即 1 CoT + 9 SC，共 10 条路径/题） |
| 总评估样本 | 各数据集完整 test/val | **总 1100 题**，各子集至少 100 题，按比例分配 |
| 原因 | 追求最佳效果 | **成本有限**；在可接受预算内比较 CoT vs SC 趋势 |

### 3.2 提示词与接口

- **论文**：针对 **completion 模型**（如 GPT-3 text-davinci、PaLM），纯 few-shot，无 system 指令。
- **本实验**：使用 **chat 模型**（Llama、Qwen 等），需显式约束输出格式，因此：
  - **算术**：system 要求 "Keep your reasoning concise (2-4 sentences). Use plain arithmetic … Always end with 'The answer is N.'"
  - **选择题（CommonsenseQA、ARC）**：要求 "The answer is (x)." 且 x 为小写 a/b/c/d/e，与选项一致。
  - **StrategyQA**：要求 "So the answer is yes." / "So the answer is no."
  - Few-shot 与论文 **Table 17（算术 8 条）、Table 15（ARC 4 条）** 以及 **Wei et al. 格式**（CommonsenseQA、StrategyQA）一致；选择题统一 "Answer Choices: (a) … (b) …" 格式，便于解析。

### 3.3 数据集

- **移除 AQuA**：因输出冗长、LaTeX 与截断导致大量空路径与解析问题，从评估与代码中完全去掉。
- **其余**：GSM8K, SVAMP, MultiArith, AddSub, SingleOp, SingleQ, ASDiv, CommonsenseQA, StrategyQA, ARC-Challenge, ARC-Easy，与论文一致（除 AQuA）。
- **MAWPS 数据集**（Koncel-Kedziorski et al., 2016）：**AddSub、MultiArith、SingleOp、SingleQ** 均为 MAWPS 基准的子集。**SVAMP**（Patel et al., 2021）与 **ASDiv**（Miao et al., 2020）为独立数据集。

### 3.4 其他实现细节

- **max_tokens**：论文约 128；本实验设为 **2048**，以适应更长推理与 chat 模型。
- **解码**：CoT temperature=0；Self-Consistency temperature=0.7，与论文一致。
- **答案聚合**：SC 采用多数投票；答案抽取支持 "The answer is …" / "… answer is …" 及小数、选项、yes/no 的规范化。

---

## 4. 论文中的主要结果（参考）

论文在 **GPT-3** 与 **PaLM** 上报告了 CoT 与 Self-Consistency 的对比，典型提升幅度如下（文献中常引）：

- **GSM8K**：Self-Consistency 相对 CoT 约 **+17.9%**
- **SVAMP**：约 **+11.0%**
- **StrategyQA**：约 **+6.4%**
- **ARC-Challenge**：约 **+3.9%**
- **AQuA**：约 **+12.2%**（本实验未做 AQuA）

论文 **Table 1**（算术）：列为 AddSub | MultiArith | ASDiv | SVAMP | GSM8K，行为一组 CoT 与一组 Self-Consistency。  
论文 **Table 2**（常识/科学）：列为 CSQA | StrategyQA | ARC-e | ARC-c，同样为 CoT vs Self-Consistency。

当时模型在数学与推理上基线较低，Self-Consistency 通过多路径投票能带来**显著**准确率提升。

论文中 **Table 1**（算术）列顺序为：**AddSub | MultiArith | ASDiv | SVAMP | GSM8K**；**Table 2**（常识）列顺序为：**CSQA | StrategyQA | ARC-e | ARC-c**。下表与实验脚本输出的 paper-style 表格一致。

---

## 5. 本实验结果（与论文同格式表格）

以下结果来自三个 run 目录的 `summary_*.txt`，模型与规模一致：**总规划 1100 题**，每子集 100 题（ARC-challenge 有一处 99/100 为单题未完成），方法为 **cot** 与 **self-consistency**（n=9）。

> **数据集分组说明**：算术表格中，**AddSub** 与 **MultiArith** 是 **MAWPS** 基准（Koncel-Kedziorski et al., 2016）的子集；**SVAMP**（Patel et al., 2021）与 **ASDiv**（Miao et al., 2020）为独立数据集；**SingleOp** 与 **SingleQ**（也属于 MAWPS）在本实验中进行了评估，但未显示在 paper 格式表格中；**GSM8K** 为独立的小学数学基准（Cobbe et al., 2021）。

### 5.1 Meta-Llama-3.1-8B-Instruct-Turbo

**Table 1 — 算术推理**

| Method | AddSub *(MAWPS)* | MultiArith *(MAWPS)* | ASDiv | SVAMP | GSM8K |
|--------|--------|------------|-------|-------|-------|
| Meta-Llama-3.1-8B-Instruct-Turbo cot | 77.0 | 100.0 | 98.0 | 90.0 | 84.0 |
| Meta-Llama-3.1-8B-Instruct-Turbo self-consistency | 75.0 | 100.0 | 98.0 | 96.0 | 86.0 |

**Table 2 — 常识推理**

| Method | CSQA | StrategyQA | ARC-e | ARC-c |
|--------|------|------------|-------|-------|
| Meta-Llama-3.1-8B-Instruct-Turbo cot | 75.0 | 77.0 | 87.0 | 89.0 |
| Meta-Llama-3.1-8B-Instruct-Turbo self-consistency | 79.0 | 76.0 | 90.0 | 89.0 |

**总体**：CoT 88.27%（971/1100）；Self-Consistency 89.45%（984/1100），**+1.18%**。

---

### 5.2 Qwen2.5-7B-Instruct-Turbo

**Table 1 — 算术推理**

| Method | AddSub *(MAWPS)* | MultiArith *(MAWPS)* | ASDiv | SVAMP | GSM8K |
|--------|--------|------------|-------|-------|-------|
| Qwen2.5-7B-Instruct-Turbo cot | 93.0 | 100.0 | 99.0 | 94.0 | 89.0 |
| Qwen2.5-7B-Instruct-Turbo self-consistency | 92.0 | 100.0 | 99.0 | 95.0 | 93.0 |

**Table 2 — 常识推理**

| Method | CSQA | StrategyQA | ARC-e | ARC-c |
|--------|------|------------|-------|-------|
| Qwen2.5-7B-Instruct-Turbo cot | 87.0 | 75.0 | 94.0 | 89.9 |
| Qwen2.5-7B-Instruct-Turbo self-consistency | 85.0 | 77.0 | 95.0 | 88.0 |

**总体**：CoT 92.45%（1016/1099，1 题未完成）；Self-Consistency 92.73%（1020/1100），**+0.28%**。

---

### 5.3 Qwen3-235B-A22B-Instruct-2507-tput

**Table 1 — 算术推理**

| Method | AddSub *(MAWPS)* | MultiArith *(MAWPS)* | ASDiv | SVAMP | GSM8K |
|--------|--------|------------|-------|-------|-------|
| Qwen3-235B-A22B-Instruct-2507-tput cot | 93.0 | 100.0 | 98.0 | 98.0 | 97.0 |
| Qwen3-235B-A22B-Instruct-2507-tput self-consistency | 93.0 | 100.0 | 99.0 | 98.0 | 97.0 |

**Table 2 — 常识推理**

| Method | CSQA | StrategyQA | ARC-e | ARC-c |
|--------|------|------------|-------|-------|
| Qwen3-235B-A22B-Instruct-2507-tput cot | 89.0 | 83.0 | 96.0 | 96.0 |
| Qwen3-235B-A22B-Instruct-2507-tput self-consistency | 89.0 | 84.0 | 97.0 | 96.0 |

**总体**：CoT 95.45%（1050/1100）；Self-Consistency 95.73%（1053/1100），**+0.28%**。

---

## 6. 三模型汇总（总体准确率）

| 模型 | CoT 准确率 | Self-Consistency 准确率 | SC 相对 CoT 提升 |
|------|------------|-------------------------|------------------|
| Meta-Llama-3.1-8B-Instruct-Turbo | 88.27% | 89.45% | **+1.18%** |
| Qwen2.5-7B-Instruct-Turbo | 92.45% | 92.73% | **+0.28%** |
| Qwen3-235B-A22B-Instruct-2507-tput | 95.45% | 95.73% | **+0.28%** |

**三模型差异简述**：三者规模与定位不同。**Meta-Llama-3.1-8B-Instruct-Turbo** 为 8B 参数；**Qwen2.5-7B-Instruct-Turbo** 为 7B 参数，在算术与常识子集上整体略优于 Llama 8B；**Qwen3-235B-A22B-Instruct-2507-tput** 为 235B 级别大模型，参数量远大于前两者，在本实验的 CoT 与 Self-Consistency 下总体准确率最高（95%+）。因此从 8B → 7B（同量级）→ 235B（大模型）形成由弱到强的能力梯度，便于观察不同模型上 SC 的收益差异。

---

## 7. 结论与讨论

1. **论文时代 vs 当前模型**  
   论文发表时（ICLR 2023），使用的多为当时的 **GPT-3、PaLM** 等模型，在数学与多步推理上基线准确率较低，**Self-Consistency** 通过多次采样与多数投票能带来**较大**提升（如 GSM8K 约 +17.9%、SVAMP 约 +11%）。

2. **本实验中的提升很小**  
   在 **Llama 3.1 8B、Qwen2.5 7B、Qwen3 235B** 上，CoT 单路径准确率已经很高（88%–95%），使用 **n=9** 的 Self-Consistency 后，总体提升仅 **约 0.3%–1.2%**，部分子集 SC 略低于 CoT（如 Qwen2.5 的 AddSub、CSQA），属正常波动。

3. **可能原因**  
   - **模型能力**：当前模型在数学与推理上更强，单路径 CoT 已足够稳定，多路径投票的边际收益变小。  
   - **路径数**：本实验为控制成本仅用 **9 条 SC 路径**，论文为 40 条；更多路径可能带来略大增益，但在高基线下预期仍有限。  
   - **任务与数据**：在已较"简单"的子集（如 MultiArith、SingleOp 常达 100%）上，SC 提升空间本就很小。

4. **能力越弱，Self-Consistency 提升越大**  
   在本实验三个模型中，**Meta-Llama-3.1-8B-Instruct-Turbo** 总体准确率最低（CoT 88.27%），Self-Consistency 带来的提升也最明显（**+1.18%**）；Qwen2.5 7B 与 Qwen3 235B 基线更高，SC 提升仅约 **+0.28%**。结合原论文中使用的 GPT-3、PaLM 等模型，在当时能力更弱、基线更低的前提下，Self-Consistency 曾带来百分之十几的显著提升，可以归纳为：**Self-Consistency 对能力相对更弱的模型提升更大**；随着模型变强、单路径 CoT 已较稳定，多路径投票的边际收益随之缩小。

5. **总结**  
   在**成本有限**的前提下，本复现完成了与论文相同格式的 CoT vs Self-Consistency 对比，并固定题目集、支持断点续跑与错误处理。实验表明：**在当代较强模型上，仅用 10 条路径的 Self-Consistency 对整体准确率的提升已经很小**；这与"论文年代模型较弱、SC 收益大；当前模型强、SC 收益微"的直观一致，也说明**方法效果与模型能力、基线准确率密切相关**——能力越弱的模型，越能从 Self-Consistency 中获益。

---

## 8. 结果文件位置

- **Llama 3.1 8B**：`results/runs/together_meta-llama-Meta-Llama-3.1-8B-Instruct-Turbo_n9_m1100/`
- **Qwen2.5 7B**：`results/runs/together_Qwen-Qwen2.5-7B-Instruct-Turbo_n9_m1100/`
- **Qwen3 235B**：`results/runs/together_Qwen-Qwen3-235B-A22B-Instruct-2507-tput_n9_m1100/`

各目录下含：  
- `summary_cot.txt` / `summary_self-consistency.txt`（与上文表格一致）  
- 各数据集的 `*_cot_*.jsonl`、`*_self-consistency_*.jsonl`（含 pred、gold、raw/paths 等）。
