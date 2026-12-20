# Qwen3.5 Mini Experts — a tiny math/code specialist + router reproduction, and a template confound

An independent, small-scale experiment led by a high-school student: **can we post-train several small Qwen3.5 models into subject specialists and add a router that sends math / code / mixed / fallback requests to the right place?**

Two findings are reported: (1) under a fixed open-thinking prompt and 1536-token budget, full-parameter math SFT raises GSM8K from 3/40 (7.5%) to 25/40 (62.5%); (2) a follow-up shows most of that gap is a **thinking-template / stopping-budget confound** — the base model already scores 13/20 (65%) when thinking is disabled via the template. The second finding is the more useful lesson for anyone evaluating tiny reasoning models.

This repository contains the training/evaluation scripts, logs, and evaluation outputs. Model weights are not committed to Git (they total ~7.7 GB); see [Weights](#weights).

## AI assistance disclosure

This project was initiated, scoped, and led by a high-school student. The student chose the architecture (specialist models + router + knowledge-base plan), set the budget and hardware constraints, selected the base models and datasets, decided which experiments were worth running, and made the final calls on every result reported here. An AI coding assistant (DeepSeek Harness, powered by DeepSeek models) acted as a research and engineering assistant: surveying datasets and related work, implementing and debugging code, operating the rented GPU, running the analyses, and drafting documentation. We disclose this so readers can weigh the work accurately.

## What was built

| Role | Base model | Training | Status |
|---|---|---|---|
| Math expert | `Qwen/Qwen3.5-0.8B` | **Full-parameter SFT** (LLM part: 752M trainable; vision tower frozen), 1 epoch | Trained + evaluated |
| Code expert | `Qwen/Qwen3.5-0.8B` | **Full-parameter SFT** (same setup), 1 epoch | Trained; **not evaluated** |
| Router | `Qwen/Qwen3.5-2B` | **LoRA** (r=16, all-linear; 23.34M trainable), 2 epochs, merged | Trained + 50-case test |

Hardware: one rented **RTX 4090 24 GB**. Software: PyTorch 2.9.1+cu128, Transformers 5.20.2, TRL 1.14.2, PEFT 0.21.3, causal-conv1d 1.7.0, flash-linear-attention 0.6.2.

## Results

### 1. Math expert (Qwen3.5-0.8B, full-parameter SFT)

Training data: **Nemotron-SFT-Math-v4** CoT subset (AoPS + Math StackExchange), filtered to prompt+target ≤ 3072 tokens and balanced across sources:

- Train: **20,135** examples (AoPS 8,135 + Math StackExchange 12,000); held-out dev: 200.
- 1 epoch, 5,034 optimizer steps, batch 1 × grad-accum 4, lr 1e-5, bf16 + gradient checkpointing.
- Training time **5,237 s (~87 min)**, train loss **0.528**, ~6,300 token/s.

Evaluation: same 60 items (40 GSM8K test + 20 held-out AoPS/MSE dev), greedy, `max_new_tokens=1536`, open thinking template (`<think>` + step-by-step prompt):

| | Base Qwen3.5-0.8B | Math SFT |
|---|---:|---:|
| GSM8K (40) | **3/40 = 7.5%** | **25/40 = 62.5%** |
| GSM8K `\boxed{}` rate | 7.5% | 85.0% |
| dev 20 strict `\boxed{}` string match | 0/20 | 0/20 |
| dev `\boxed{}` rate | 0% | 35% (7/20) |

**Important caveat — this is not evidence of a reasoning leap.** The base model was being cut off inside a long self-checking loop. In a local follow-up (Qwen3.5-0.8B Q4_K_M via Ollama, same first 20 GSM8K questions):

- Varying `num_predict` from 512 → 8192 with the open thinking prompt gave only 0/20, 0/20, 2/20, 1/20, 1/20 (and 1/7 at 8192, stopped early). Extra token budget alone does not fix the loop.
- The **base model with a non-thinking template** (`<think>\n\n</think>\n\n` pre-filled) scored **13/20 = 65%** (boxed 19/20, ~525 tokens), vs. **12/20 = 60%** for the SFT model on the same 20 items.
- Local Q4 base at budget 1536 scored 2/20, identical to BF16 base on the pod for those 20 items, so the quantization does not explain the gap.

**Conclusion:** under a fixed thinking-format + 1536-token budget, SFT teaches the model to stop over-thinking, follow the format, and finish with a boxed answer — raising 7.5% → 62.5%. But the base model already reaches a comparable score when thinking is disabled via the template. The improvement is best described as **format / thinking-mode / budget alignment**; a claim of new mathematical reasoning is not supported by this round. Identifying this confound is itself a useful outcome: it shows how large a template choice alone can be in tiny-model evaluations, and it motivates harder out-of-distribution tests and RLVR next.

### 2. Code expert (Qwen3.5-0.8B, full-parameter SFT)

- Data: **OpenCodeReasoning** (split_0, 6 shards, 113,574 rows → filtered to ≤2048 tokens, 9,000 train + 100 dev; source: Codeforces/AtCoder/HackerEarth/CodeChef/AIZU).
- 1 epoch, 2,250 steps, train loss **0.603**, 5,711 token/s, 2,279 s (~38 min).
- Caveat: the 9,000 training rows come from only **1,440 unique problem IDs** (~6.25 reasoning/code samples per problem). No standalone code benchmark was run in this iteration.

### 3. Router (Qwen3.5-2B LoRA)

Task: read a user query and return strict JSON: `{"route": "math"|"code"|"mixed"|"fallback", "tasks": [{"expert": "math"|"code", "goal": "..."}], "verify": "answer"|"sandbox"|"none", "confidence": 0..1}`.

- Synthetic data: 4,113 train (math 2,360 / code 1,073 / mixed 435 / fallback 245), 235 dev, and a handcrafted **50-case test** (math 20, code 15, mixed 10, fallback 5).
- LoRA r=16 α=32, 2 epochs (516 steps), lr 2e-4, batch 4 × grad-accum 4, 882.8 s (~15 min), train loss **0.0174**.
- **Test result: schema-valid 50/50, route accuracy 50/50, task-expert-order accuracy 50/50 (all four categories 100%).**
- Caveat: the test set is authored/templated in the same style and schema as training, so 100% shows the router learned the intended protocol, not open-world generalization. Only the routing plan was tested — actual end-to-end expert invocation is not wired yet.

## Repository layout

```
README.md
REPORT.md                 detailed methods, results, caveats, reproduction notes
requirements.txt
LICENSE                   MIT for this repo's code; data/models keep their own licenses
scripts/
  train_sft.py            full-parameter SFT (math/code) for Qwen3.5-0.8B
  eval_sft.py             base-vs-SFT math evaluation
  local_budget_eval.py    local Ollama token-budget sweep (Q4_K_M GGUF)
  local_prompt_eval.py    local prompt/thinking-mode ablation
  router/
    make_router_data.py   synthetic router data generator (train/dev/test50)
    train_router_lora.py  LoRA SFT for Qwen3.5-2B router + merge
    eval_router.py        50-case schema/route/task evaluation
results/
  eval_main.json        per-item base vs SFT generations + summary
  router_eval_results.json  50-case router outputs + summary
  local_budget_results.jsonl / local_prompt_results.jsonl
  train_*.log           training logs
data/
  router_test50.jsonl   50 handcrafted router test cases (with expected JSON)
```

## Weights

Weights are kept locally / off Git because of size. SHA-256 of the saved `model.safetensors`:

| Model | Size (bytes) | SHA-256 |
|---|---:|---|
| `qwen35_08b_math_sft_ep1/final` | 1,706,030,528 | `47dcfcd8ca5fe42946dcf81ae0709958727b564816fb535a4b72b489b0350297` |
| `qwen35_08b_code_sft_ep1/final` | 1,706,030,528 | `e6418f3f142b1e0d2d7649afb5cc067c05e22dc0d4b77a954d59a8976eb80e7f` |
| `qwen35_2b_router_sft/final` | 4,426,558,864 | `86d6a9a0dd108de5d5b37ca29586867149dddf9791c318d3e3be828ccc40763a` |

## Data & licenses

- `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`: Apache-2.0.
- `nvidia/Nemotron-SFT-Math-v4`: CC BY 4.0 / CC BY-SA 4.0 per sample.
- `openai/gsm8k`: MIT.
- `nvidia/OpenCodeReasoning`: see its Hugging Face model card.
- Router training/test data in this repo are synthetic templates written for this project.

## Feedback welcome

The most useful critique would be on: (1) whether the math comparison can be made fair without a template confound, (2) how to evaluate the router beyond templated in-distribution cases, and (3) whether a shared structured hand-off protocol between independently fine-tuned experts is the right interface.
