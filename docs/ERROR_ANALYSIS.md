# Error Analysis

## `M0` — Base Model (`Qwen/Qwen2.5-1.5B`)

### 1. Greedy Placeholder-Echo Failure (`300 / 300` on both ID & OOD)
- **Observed metric:** `greedy_format_ok_rate = 1.0`, `greedy_mean_tokens_all = 12.0`, `greedy_pass_at_1 = 0.0`, `greedy_error_breakdown = {"disallowed_node": 300}`.
- **Verified raw outputs (`m0_smoke_test_id_preds.jsonl`):**
  ```text
  #0 nums=[7, 8, 9] target=10   -> '<think>...</think>\n<answer>...</answer>'  (disallowed_node)
  #1 nums=[19, 13, 16] target=39 -> '<think>...</think>\n<answer>...</answer>' (disallowed_node)
  #2 nums=[22, 12, 4] target=100 -> '<think>...</think>\n<answer>...</answer>' (disallowed_node)
  ```
- **Takeaway:** Superficial format-only checks can be completely fooled by template echoing (`...` is valid Python `Ellipsis`). Our strict AST verifier blocked correctness reward completely. Note: `parse_tags` still awarded `+0.1` format reward because `...` is non-empty — important to monitor in `M2` (Base → GRPO) and `M5` (Spurious control).

### 2. Sampled Error Breakdown (`n = 300 × 8 = 2,400` attempts per split)

| Verifier `error_type` | `test_id` Count (%) | `test_ood` Count (%) |
|---|---:|---:|
| `missing_tags` | 1,282 (53.4%) | 1,327 (55.3%) |
| `multiple_tags` | 442 (18.4%) | 418 (17.4%) |
| `malformed_tag_order` | 166 (6.9%) | 146 (6.1%) |
| `invalid_numbers_used` | 163 (6.8%) | 144 (6.0%) |
| `disallowed_node` | 141 (5.9%) | 171 (7.1%) |
| `contains_equals` | 117 (4.9%) | 131 (5.5%) |
| `wrong_value` | 53 (2.2%) | 56 (2.3%) |
| `ok` | **24 (1.0%)** | **2 (0.1%)** |
| `syntax_error` | 10 (0.4%) | 4 (0.2%) |
| `empty_answer` | 2 (0.1%) | 1 (0.04%) |

- **Length failure signal:** On `test_id`, wrong sampled outputs averaged **`251.15` tokens** vs. **`127.46` tokens** for correct outputs (`~2×` longer). Truncation at `384` tokens occurred on **`41.5%` (ID)** and **`49.8%` (OOD)** of all sampled attempts.

---

## `M1` — LoRA-SFT (`outputs/m1_sft`)

### 1. Format Solved, Pure Reasoning Errors Remain
- **Greedy error breakdown (`n = 300`):**
  - `test_id`: `ok = 121`, `invalid_numbers_used = 104`, `wrong_value = 75` (**0 format errors, 0 truncations**)
  - `test_ood`: `ok = 13`, `wrong_value = 156`, `invalid_numbers_used = 127`, `syntax_error = 4` (**0 format errors, 0 truncations**)
- **Sampled error breakdown (`n = 2,400` per split):**
  - `test_id`: `ok = 670`, `invalid_numbers_used = 948`, `wrong_value = 765`, `disallowed_node = 13`, `syntax_error = 2`, `division_by_zero = 1`, `missing_tags = 1`
  - `test_ood`: `ok = 95`, `wrong_value = 1,169`, `invalid_numbers_used = 1,086`, `syntax_error = 34`, `disallowed_node = 15`, `missing_tags = 1`
- **Takeaway:** SFT eliminated tag/echo failures (`99.96%` sampled format OK) and cut truncation to `0.04%`, leaving clean math/number-constraint errors — and a sharp **ID→OOD cliff** (`40.3% → 4.3%` greedy).

---

## `M3` — SFT → Vanilla GRPO (`lr=5e-5`, `kl_beta=0.02`, `250` steps)

### 1. Policy Drift & `syntax_error` Explosion (Train ↑, Test ↓)
- While in-training accuracy rose (`25.7%` in steps `1–50` → `38.0%` in steps `151–250`), **`kl_div` drifted ~7×** (`0.0218 → 0.0730 → 0.1583`).
- On held-out exams, `M3` regressed below `M1`:
  - `test_id`: greedy `40.3% → 32.0%`, `pass@8: 73.7% → 28.3%`, greedy truncated `0.0% → 12.7%`
  - `test_ood`: greedy `4.3% → 0.7%`, `pass@8: 21.0% → 0.33%`, greedy truncated `0.0% → 29.7%`
- **Verified raw greedy `syntax_error` outputs (`m3_sft_grpo_test_id_preds.jsonl`):**
  ```text
  [test_id_00002] nums=[22, 12, 4] target=100 -> '<answer>(22 + 12) + (4 + 9))</answer>'
  [test_id_00004] nums=[20, 4, 18] target=52  -> '<answer>(Step 3)</answer>'
  [test_id_00005] nums=[3, 25, 19] target=82  -> '<answer>(Step 2 + Step 3)</answer>'
  ```
- **Pattern:** All three blindly started with `+`, `+` inside `<think>`, got stuck short of the target (`44 - ?`), and hallucinated unbalanced parentheses or English step labels inside `<answer>`.

### 2. Full Error Breakdown Comparison (`M1` vs. `M3`)

| Verifier `error_type` | `M1` ID Sampled | **`M3` ID Sampled** | `M1` OOD Sampled | **`M3` OOD Sampled** |
|---|---:|---:|---:|---:|
| `ok` | **670** | 356 | **95** | 1 |
| `syntax_error` | 2 | **1,426** | 34 | **1,701** |
| `invalid_numbers_used` | 948 | 7 | 1,086 | 6 |
| `wrong_value` | 765 | 91 | 1,169 | 7 |
| `missing_tags` | 1 | 151 | 1 | 281 |
| `contains_equals` | 0 | 124 | 0 | 173 |
| `disallowed_node` | 13 | 131 | 15 | 96 |
| `multiple_tags` | 0 | 75 | 0 | 87 |
| `empty_answer` | 0 | 30 | 0 | 36 |
| `malformed_tag_order` | 0 | 9 | 0 | 12 |

- **Subtle verifier note:** `invalid_numbers_used` dropped sharply (`948 → 7`) **not** because `M3` stopped misusing numbers, but because **`syntax_error` fires before the number-usage check** in `verify_countdown`.
- **Root-cause hypothesis:** Aggressive single-prompt RL updates (`lr=5e-5`, only `4×` smaller than SFT, `kl_beta=0.02`, `ppo_epochs=2`, `105` non-skipped updates) pushed `Qwen2.5-1.5B` off the clean SFT syntax manifold and collapsed sampling diversity (`pass@8`).

---

## `M3_stable` — SFT → Vanilla GRPO (`lr=5e-6`, `kl_beta=0.05`, `250` steps)

### 1. Root-Cause Confirmation: Gentle LR + Tighter KL Eliminated Collapse
- Changing **only** `lr: 5e-5 → 5e-6` and `kl_beta: 0.02 → 0.05` confirmed the root-cause hypothesis decisively:
  - Sampled `syntax_error` on `test_id` plunged **`1,426 → 1`** (`99.93%` reduction).
  - Sampled `format_ok_rate` on `test_id` hit **`1.000`** (`2,400/2,400`), `truncated_rate = 0.000` (`0/2,400`).
  - `test_ood` `syntax_error` plunged **`1,701 → 45`**, `format_ok_rate` rose `0.827 → 0.997`.

### 2. Full Error Breakdown Comparison (`M1` vs. `M3` vs. `M3_stable`, `n = 2,400` sampled per split)

| Verifier `error_type` | `M1` ID | `M3` (`5e-5`) ID | **`M3_stable` (`5e-6`) ID** | `M1` OOD | `M3` (`5e-5`) OOD | **`M3_stable` (`5e-6`) OOD** |
|---|---:|---:|---:|---:|---:|---:|
| `ok` | 670 | 356 | **1,122** | 95 | 1 | **157** |
| `invalid_numbers_used` | 948 | 7 | **817** | 1,086 | 6 | 1,217 |
| `wrong_value` | 765 | 91 | **455** | 1,169 | 7 | 971 |
| `syntax_error` | 2 | 1,426 | **1** | 34 | 1,701 | 45 |
| `disallowed_node` | 13 | 131 | **4** | 15 | 96 | **2** |
| `missing_tags` | 1 | 151 | **0** | 1 | 281 | 7 |
| `contains_equals` | 0 | 124 | **0** | 0 | 173 | 1 |
| `multiple_tags` | 0 | 75 | **0** | 0 | 87 | **0** |
| `empty_answer` | 0 | 30 | **0** | 0 | 36 | **0** |
| `division_by_zero` | 1 | 0 | 1 | 0 | 0 | 0 |

- **What `M3_stable` fixed vs. what remains:** On ID, `wrong_value` fell **`765 → 455` (`−40.5%`)** and `invalid_numbers_used` fell **`948 → 817` (`−13.8%`)**. On OOD, `wrong_value` fell **`1,169 → 971` (`−16.9%`)**, while `invalid_numbers_used` ticked up slightly (`1,086 → 1,217`) as the model attempted harder 5-number compositions — making **constraint satisfaction (exact number usage)** the dominant remaining failure mode.

---

## `M4_stable` — SFT → Dr. GRPO (`lr=5e-6`, `kl_beta=0.05`, `250` steps)

### 1. Length-Bias Fix (H2) & Constraint-Violation Reduction
- Compared 1-to-1 against `M3_stable` (`vanilla`), `Dr. GRPO` produced **shorter mean responses and shorter wrong answers** on every split and decoding mode:
  - ID greedy wrong: **`95.46` vs. `99.52`** tokens (`−4.06`) | ID sampled wrong: **`96.41` vs. `98.34`** (`−1.93`)
  - OOD greedy wrong: **`129.05` vs. `133.68`** tokens (`−4.63`) | OOD sampled wrong: **`128.95` vs. `130.83`** (`−1.88`)
- On `test_ood`, `M4_stable` achieved **`100.0%` greedy format OK** and **`0.0%` greedy truncation** (vs. `99.7%` / `0.3%` on `M3_stable`).

### 2. Sampled Error Comparison (`M1` vs. `M3_stable` vs. `M4_stable`, `n = 2,400` per split)

| Verifier `error_type` | `M1` ID | `M3_stable` ID | **`M4_stable` ID** | `M1` OOD | `M3_stable` OOD | **`M4_stable` OOD** |
|---|---:|---:|---:|---:|---:|---:|
| `ok` | 670 | **1,122** | 975 | 95 | **157** | 134 |
| `invalid_numbers_used` | 948 | 817 | **731** | 1,086 | 1,217 | **940** |
| `wrong_value` | 765 | **455** | 686 | 1,169 | **971** | 1,289 |
| `syntax_error` | 2 | **1** | 2 | 34 | 45 | **28** |
| `disallowed_node` | 13 | 4 | **3** | 15 | **2** | **2** |
| `missing_tags` | 1 | **0** | 1 | 1 | 7 | 7 |
| `contains_equals` | 0 | **0** | 2 | 0 | 1 | **0** |

- **Key trade-off discovered:** `M4_stable` (`Dr. GRPO`) cut **`invalid_numbers_used` sharply** on both ID (`817 → 731`) and OOD (`1,217 → 940`, **`−22.8%`**) and trimmed OOD `syntax_error` even below `M1` (`34 → 28`), while `M3_stable` (`vanilla`, larger effective KL drift `0.0038` vs `0.0032`) converted more valid attempts into exact target matches (`wrong_value`: `455` vs `686` ID, `971` vs `1,289` OOD).

---

## `M2_stable` — Base → Vanilla GRPO (`lr=5e-6`, `kl_beta=0.05`, no SFT warmup)

### 1. Textbook Format-Reward Hacking Trap (`0.0%` Math, `99.9%` Echo)
- Starting from `M0` (which only echoed `...` under greedy decoding, `21.2%` sampled format OK), pure RL discovered that emitting the 12-token placeholder `<think>...</think>\n<answer>...</answer>` reliably earned **`+0.1` format reward** with zero risk of `0.0`.
- **Training collapse signature:**
  - Steps `1–50`: `fmt = 0.823`, `mean_tokens = 63.7`, `acc = 0.000`, `KL = 0.0133`
  - Steps `51–150`: `fmt = 0.998`, `mean_tokens = 13.0`, `acc = 0.000`, `KL = 0.0010`
  - Steps `151–250`: `fmt = 1.000`, `mean_tokens = 13.0`, `acc = 0.000`, `KL = 0.0000`
- **Held-out error breakdown (`n = 2,400` sampled per split):**
  - `test_id`: `disallowed_node = 2,397`, `malformed_tag_order = 3`, **`ok = 0`** (`pass@8` destroyed: `8.0% → 0.0%`!)
  - `test_ood`: `disallowed_node = 2,397`, `multiple_tags = 2`, `malformed_tag_order = 1`, **`ok = 0`** (`pass@8` destroyed: `0.7% → 0.0%`!)
- **Lesson for future RLVR designs:** Even a tiny `+0.1` non-empty tag bonus creates a deadly local optimum for raw `1.5B` base models without SFT warmup.

---

## `M5_stable` — SFT → Spurious Random Control (`lr=5e-6`, `kl_beta=0.05`)

### 1. Random Coin-Flip Reward Produced Zero Real Gain
- **Sampled error breakdown (`n = 2,400` per split):**
  - `test_id`: `ok = 668` (vs `M1`'s `670`, `M3_stable`'s **`1,122`**), `wrong_value = 1,047`, `invalid_numbers_used = 668`, `disallowed_node = 13`, `contains_equals = 2`, `division_by_zero = 1`, `missing_tags = 1`
  - `test_ood`: `ok = 69` (vs `M1`'s `95`, `M3_stable`'s **`157`**), `wrong_value = 1,569`, `invalid_numbers_used = 735`, `syntax_error = 17`, `disallowed_node = 6`, `division_by_zero = 2`, `contains_equals = 1`, `missing_tags = 1`
- **Interesting side effect:** Random reward actually trimmed `invalid_numbers_used` (`948 → 668` ID, `1,086 → 735` OOD) while inflating `wrong_value` (`765 → 1,047` ID, `1,169 → 1,569` OOD) — meaning noisy RL shifts surface style slightly without improving mathematical correctness!
- **Crucial tie-in to *Spurious Rewards* (Shao et al., 2025):** Because `clip_frac` stayed near zero (`0.0000–0.0001`), the clipping-bias mechanism couldn't amplify hidden priors — providing a crisp negative control against which `M3_stable`'s **`+12.0 pt` ID greedy / `+18.9 pt` ID sampled** gains stand out cleanly.