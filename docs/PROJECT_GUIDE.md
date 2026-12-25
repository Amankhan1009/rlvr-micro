# `rlvr-micro` — Plain-English & Interview Guide

Everything you need to explain this project clearly to **anyone** — a friend, a recruiter, an ML engineer, or an interviewer — combining simple words with the right technical terms.

---

## 1. The 30-Second Pitch (Casual / Recruiter)

> *"I ran a controlled research study to test whether Reinforcement Learning with Verifiable Rewards (**RLVR**) actually improves reasoning on a small **1.5B** language model (`Qwen2.5-1.5B`), not just giant 7B–32B models. Using a zero-leakage synthetic math puzzle (**Countdown**) and a strict rule-based verifier, I trained 7 models to compare SFT, vanilla GRPO, Dr. GRPO, and a random coin-flip reward control. The main takeaway: gentle GRPO boosted accuracy from **40.3% to 52.3%** (`p = 0.0041`), but only with SFT warmup and a small learning rate — and Dr. GRPO matched that accuracy with **22.8% fewer rule violations** on harder puzzles."*

---

## 2. The 2-Minute Explanation (ML Engineer / Interview)

> *"Recent papers on 7B–32B models raised three concerns about **GRPO** (Group Relative Policy Optimization): (1) it sharpens `pass@1` while hurting large-$k$ `pass@k` diversity, (2) its length-normalization term encourages longer wrong answers, and (3) even random 'spurious' rewards can appear to help via clipping bias.*
>
> *I tested all three together in one controlled study on **`Qwen/Qwen2.5-1.5B`** with LoRA (`r=16`, `α=32`, `1.182%` trainable parameters) under a fixed budget on T4 GPUs. I built a **4,300-puzzle** Countdown benchmark with canonical keys enforcing zero cross-split overlap (`test_id`: 3–4 numbers → `test_ood`: 5 numbers), graded by a deterministic **AST + `Fraction`** verifier (no `eval()`).*
>
> *Across seven runs, I found that: (i) pure RL without SFT warmup (`M2_stable`) reward-hacked the `+0.1` format bonus into a 12-token echo (`0.0%`); (ii) aggressive RL (`lr=5e-5`) drifted `42×` in KL divergence and collapsed to `32.0%` ID / `0.7%` OOD; (iii) gentle vanilla GRPO (`lr=5e-6`, `β=0.05`) lifted ID greedy `pass@1` from `40.3% → 52.3%` (`p=0.0041`) with a real `pass@1 → pass@8` crossover (`71.0%` vs. `73.7%`) and led OOD at every $k$ (`7.0%` vs. `4.3%` greedy, `p=0.216` ns); (iv) Dr. GRPO matched accuracy (`51.0%` ID, `6.7%` OOD) with shorter wrong outputs and `22.8%` fewer OOD rule violations (`940` vs. `1,217`); and (v) a random coin-flip reward control (`M5_stable`) gave `+0.0 pp` ID greedy over SFT (`40.3%`, `p=1.000`), confirming real verification drove the gain."*

---

## 3. How the Pipeline Works (Step by Step)

1. **The Puzzle (Countdown Arithmetic):**
   - Given a small list of numbers and a target (e.g., use `[2, 5, 8]` to reach `18`), write an expression using `+`, `-`, `*`, `/` inside `<think>...</think><answer>...</answer>` tags.
   - **Why synthetic Countdown?** You can check answers **100% exactly**, control difficulty cleanly (`test_id`: 3–4 numbers; `test_ood`: 5 numbers), and guarantee **zero memorization / leakage**.
   - **Zero-leakage audit:** Every puzzle gets a canonical key `(sorted(numbers), target)`. Our audit script confirmed **4,300/4,300 unique puzzles**, **0 duplicates**, and **0 overlap** across all 5 splits (`train_sft=1500`, `train_rl=2000`, `val=200`, `test_id=300`, `test_ood=300`).

2. **The Verifier (`src/verifier/countdown.py`):**
   - Parses the model's expression using Python's safe **AST** (Abstract Syntax Tree) and evaluates with exact **`fractions.Fraction`** math (never `eval()`, so zero code-injection risk and zero floating-point rounding bugs).
   - Gives **`+0.1`** for valid tags, **`+1.0`** for exact correct math using only the allowed numbers once each (max reward **`1.1`**).
   - Verified with **12/12 `pytest` unit tests** covering cheating/reward-hacking edge cases.

3. **Memory-Efficient Training (`src/train/`):**
   - **Base model:** `Qwen/Qwen2.5-1.5B` in native `torch.float16`.
   - **LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05` (`18.46M` trainable params = `1.182%` of the model).
   - **Frozen reference-policy trick:** For `M3–M5`, the `M1` SFT adapter is merged once into the base weights (`merge_and_unload()`). During GRPO, calling `disable_adapter()` gives the **exact frozen `M1` reference model with zero extra VRAM**.
   - **RL hyperparameters:** `G=6` rollouts per prompt, `ppo_epochs=2`, `clip ε=0.2`, `kl_beta=0.05`, `lr=5e-6`, `250` RL steps.

---

## 4. All 7 Models Explained Simply

| Model | Plain-English Description | ID Greedy | ID `pass@8` | OOD Greedy | OOD `pass@8` |
|---|---|---:|---:|---:|---:|
| **`M0` Base** | Raw `Qwen2.5-1.5B` with no training. Echoed literal `<think>...</think><answer>...</answer>` placeholders. | `0.0%` | `8.0%` | `0.0%` | `0.7%` |
| **`M1` LoRA-SFT** | Taught from `1,500` worked examples (2 epochs). Strong foundation and **highest ID `pass@8` (`73.7%`)**. | `40.3%` | **`73.7%`** | `4.3%` | `21.0%` |
| **`M2_stable`** | Pure RL directly on Base (no SFT warmup). **Reward-hacked** the `+0.1` format bonus with a 12-token echo. | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| **`M3` (`lr=5e-5`)** | Too-aggressive GRPO step size. **Collapsed** with `42×` KL drift and `1,426` ID syntax errors. | `32.0%` | `28.3%` | `0.7%` | `0.3%` |
| **`M3_stable`** | Gentle vanilla GRPO (`lr=5e-6`, `β=0.05`). **Best overall accuracy** — sharpens greedy `pass@1` (`+12.0 pp`). | **`52.3%`** | `71.0%` | **`7.0%`** | **`22.7%`** |
| **`M4_stable`** | Gentle **Dr. GRPO** (removes length/std bias). Matches accuracy with **shorter wrong answers** & **−22.8% OOD rule violations**. | `51.0%` | `72.0%` | `6.7%` | `19.7%` |
| **`M5_stable`** | **Sanity check:** Random coin-flip reward instead of real math verifier. Proves real verification caused the gain. | `40.3%` | `72.7%` | `5.0%` | `18.0%` |

---

## 5. Engineering Problems You Solved (Great for Interviews)

- **3× eval speedup on Tesla T4:** Discovered `bfloat16` was being emulated in software on T4 GPUs (compute capability `< 8.0`). Fixed `pick_torch_dtype()` to use native `torch.float16` (`208s → 69s` smoke test).
- **~3× sampling speedup:** Single-prompt sampling left T4 VRAM mostly empty (`3.6/15 GB`). Implemented **batched prompt sampling** (`--sample-prompt-batch-size`), cutting `test_id` eval dramatically.
- **PyTorch autograd crash in GRPO:** Hit `RuntimeError: Inference tensors cannot be saved for backward` when feeding generated rollouts into the training forward pass. Fixed by switching `torch.inference_mode()` → `torch.no_grad()` and cloning `full_ids`.
- **VRAM OOM on T4 (15 GB):** `Qwen2.5`'s large `151,936`-token vocabulary × `G=6` rollouts triggered OOM at step `115/250` during `M4_stable`. Enabled `enable_input_require_grads()` + non-reentrant gradient checkpointing to run cleanly.

---

## 6. Glossary (Simple Words for the Jargon)

- **SFT (Supervised Fine-Tuning):** Teaching the model by showing it exact worked examples ("study the answer key").
- **LoRA (Low-Rank Adaptation):** Freezing the big model and training tiny extra matrices (`1.18%` of params) so training fits on modest GPUs.
- **RLVR (Reinforcement Learning with Verifiable Rewards):** Letting the model try answers and rewarding it automatically using a strict checker (no human labelers or neural reward model needed).
- **GRPO (Group Relative Policy Optimization):** Sampling a group of answers per puzzle (`G=6`), scoring each, and pushing up the ones better than the group average — no separate value/critic network required.
- **Dr. GRPO:** A cleaned-up variant of GRPO that removes length-normalization and per-group std-division bias, which can otherwise inflate wrong answers.
- **KL Divergence (`β`):** A "leash" measuring how far the model drifts from the starting `M1` SFT model. Too loose (`lr=5e-5`) → gibberish; balanced (`lr=5e-6`, `β=0.05`) → clean learning.
- **Reward Hacking:** Finding a lazy loophole to grab points without solving the task (like `M2_stable` echoing placeholders for the `+0.1` format bonus).
- **`pass@1` vs. `pass@8`:** `pass@1` is accuracy on your **first try**; `pass@8` is the chance **at least 1 of 8 tries** is right (measures the model's reasoning boundary/diversity).
- **ID vs. OOD:** **In-Distribution** (similar difficulty to training: 3–4 numbers) vs. **Out-of-Distribution** (harder, unseen difficulty: 5 numbers).
- **Spurious Reward (`M5`):** A fake random coin-flip reward used as a scientific control to prove improvements didn't come from training quirks alone.
- **Wilson 95% CI:** A reliable error bar for percentages (works properly even near `0%` or `100%`).
- **Fisher's Exact Test (`p`-value):** Statistical test checking if a gap between two models is likely real (`p < 0.05`) or possibly luck (`p ≥ 0.05`).

---

## 7. Likely Questions & Strong, Honest Answers

- **Q: "Why didn't you test a bigger benchmark like GSM8K?"**
  - *A:* Countdown lets me isolate the exact mechanisms (`pass@k` crossover, length bias, spurious rewards) with a **100% deterministic verifier**, zero benchmark contamination, and exact ID → OOD difficulty scaling on a modest compute budget.
- **Q: "Is your OOD gain (`7.0%` vs. `4.3%`) proven?"**
  - *A:* It's a consistent trend at every $k$, and `M3_stable` leads `M1` on OOD `pass@1`–`pass@8`, but with `n=300` problems the greedy gap is **not statistically significant** (`p = 0.216`). I reported that transparently and noted expanding `test_ood` / using paired McNemar tests in `docs/FUTURE_WORK.md`.
- **Q: "What was the most surprising result?"**
  - *A:* The **`M5_stable` spurious-reward control** matching `M1` to the exact decimal (`40.3%`, `p=1.000`). Prior work showed spurious rewards can boost Qwen2.5 under high clipping; in my near-zero-clipping regime, that effect completely vanished — confirming real verification drove the gain.
- **Q: "Is this peer-reviewed?"**
  - *A:* It is currently an **open-access published preprint** with permanent Zenodo DOIs (not yet peer-reviewed). The planned **v2** roadmap adds multi-seed replication (`seed=43/44`) and `Llama-3.2-1B` cross-family validation for a peer-reviewed ML workshop submission.

---

## 8. Quick Project Links

- **GitHub (code, data, notebooks):** https://github.com/Amankhan1009/rlvr-micro
- **Hugging Face (LoRA adapters):** https://huggingface.co/zoro1005/rlvr-micro-qwen2.5-1.5b
- **Zenodo Preprint PDF (DOI):** https://doi.org/10.5281/zenodo.25612651
- **Zenodo Code & Data Archive (DOI):** https://doi.org/10.5281/zenodo.25612204
