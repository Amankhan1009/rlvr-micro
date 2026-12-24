# Where Do Tiny-Model RLVR Gains Really Come From? An Empirical Study of GRPO, Dr. GRPO, SFT Warmup, and Spurious Rewards on `Qwen2.5-1.5B`

**Author:** Md Aman Alam (`github.com/Amankhan1009/rlvr-micro`)  
**Status:** Reproducible empirical study / workshop-ready draft (December 2026)

---

## Abstract

Reinforcement Learning with Verifiable Rewards (RLVR) using Group Relative Policy Optimization (GRPO) has rapidly become the standard recipe for post-training reasoning language models. However, recent critical studies on `7B–32B` models raise three sharp concerns: (1) RLVR may sharpen `pass@1` while narrowing large-`k` `pass@k`, (2) vanilla GRPO contains a length-normalization bias that inflates wrong responses, and (3) spurious or random rewards can sometimes amplify pretraining priors without genuine verification. We investigate **all three questions together** under a fixed, modest **LoRA compute budget on `Qwen/Qwen2.5-1.5B`** (free-tier T4 GPUs) using a zero-leakage synthetic **Countdown** arithmetic task (`4,300` canonical-unique puzzles; ID: `3–4` numbers → OOD: `5` numbers) and a deterministic AST + `Fraction` verifier (`12/12` unit tests passing).

Across seven controlled runs (`M0`, `M1`, `M2_stable`, `M3`, `M3_stable`, `M4_stable`, `M5_stable`), four findings stand out:
1. **Both SFT warmup and conservative RL step size are essential.** Pure RL from the base model (`M2_stable`) collapsed into format-reward hacking (`2,397/2,400` 12-token `<think>...</think><answer>...</answer>` echoes, `0.0%` accuracy). Aggressive `SFT → GRPO` (`M3`, `lr=5e-5, kl_beta=0.02`) drifted `42×` farther in KL (`0.1583` vs. `0.0038`), exploding sampled `syntax_error` from `2 → 1,426` and dropping accuracy below SFT (`32.0%` vs. `40.3%` ID).
2. **Gentle verifiable RL yields large, statistically significant ID gains.** `M3_stable` (`lr=5e-6, kl_beta=0.05`) raised `test_id` greedy `pass@1` from `40.3% → 52.3%` (`+12.0 pp`, Fisher exact `p = 0.0041`) and sampled `pass@1` from `27.9% → 46.8%` (`+18.8 pp`), while reproducing the classic **ID `pass@1 → pass@8` crossover** (`M1`: `73.7%` vs. `M3_stable`: `71.0%`). On `test_ood`, `M3_stable` led at every `k ∈ {1, 2, 4, 8}` (`7.0%` vs. `4.3%` greedy, `22.7%` vs. `21.0%` `pass@8`), though the `+2.67 pp` greedy gap is not statistically significant at `n = 300` (`p = 0.216`).
3. **Dr. GRPO (`M4_stable`) matches accuracy while reducing length and rule violations.** Compared 1-to-1 against `M3_stable`, Dr. GRPO achieved statistically indistinguishable accuracy (`51.0%` ID, `6.7%` OOD; `p ≥ 0.806`), **shorter wrong answers** on both splits (`95.5` vs. `99.5` tokens ID greedy; `129.1` vs. `133.7` OOD greedy), and **`22.8%` fewer OOD `invalid_numbers_used` errors** (`940` vs. `1,217`).
4. **Random coin-flip rewards (`M5_stable`) produce zero real gain.** Replacing the real verifier with a deterministic random `0/1` reward (with `clip_frac ≈ 0.0001`) left `test_id` greedy `pass@1` at exactly `40.3%` (`+0.0 pp` vs. `M1`, `p = 1.000`), significantly below both `M3_stable` (`p = 0.0041`) and `M4_stable` (`p = 0.0110`).

---

## 1. Introduction

Post-training language models with outcome-based verifiable rewards has transformed open-source reasoning research. *DeepSeekMath* (Shao et al., 2024) introduced GRPO to remove PPO's memory-heavy critic network, and *DeepSeek-R1* (DeepSeek-AI, 2025) demonstrated that rule-based rewards can elicit self-reflection and long chains of thought. Subsequent work explored synthetic verifiable logic puzzles (*Logic-RL*, Xie et al., 2025) and scalable training stabilization (*DAPO*, Yu et al., 2025).

Yet a wave of critical 2025 studies tempered pure-RL optimism:
- *Dr. GRPO* (Liu et al., 2025) identified an optimization bias in vanilla GRPO's length and group-standard-deviation normalization that inflates response length, especially on incorrect answers.
- Yue et al. (2025) showed that RLVR often improves sampling efficiency (`pass@1`) while shrinking the reasoning boundary (`pass@k` at large `k`) relative to the base model.
- *Spurious Rewards* (Shao et al., 2025) demonstrated that `Qwen2.5-Math-7B` can achieve large benchmark jumps even from random or inverted rewards due to PPO clipping bias amplifying pretraining priors.

Most of these analyses examine `7B–32B` models on multi-node clusters. For solo researchers and practitioners working with **`0.5B–1.5B` models on free-tier GPUs**, the practical question remains open: *when you actually apply LoRA-GRPO to a tiny model, how much of the gain comes from genuine verification versus warmup, optimization bias, or spurious rewards?*

---

## 2. Related Work

- **GRPO & RLVR Foundations:** *DeepSeekMath* (Shao et al., 2024) replaced PPO's value head with group-relative normalized advantages. *DeepSeek-R1* (DeepSeek-AI, 2025) scaled pure RL (*R1-Zero*) and cold-start SFT + RL (*R1*), while distilling its smallest open models (`1.5B`, `7B`) rather than training them directly with RL.
- **SFT vs. RL Generalization:** Chu et al. (2025) showed on controlled rule-shift tasks that RL generalizes better out-of-distribution than SFT, though SFT remains crucial as a format/stability warmup. *Logic-RL* (Xie et al., 2025) confirmed that ~5K synthetic verifiable logic puzzles elicit structured deduction at `7B` scale.
- **Critical RLVR Studies:** *DAPO* (Yu et al., 2025) addressed long-CoT instability and zero-variance batches via dynamic sampling and token-level loss. *Dr. GRPO* (Liu et al., 2025) removed GRPO's per-sequence length and std-normalization biases. Yue et al. (2025) emphasized `pass@k` boundary curves over `pass@1` alone. *Spurious Rewards* (Shao et al., 2025) cautioned that clipping bias can create illusory gains on Qwen2.5 under random rewards.

---

## 3. Experimental Setup

### 3.1 Task, Dataset & Zero-Leakage Audit
We synthesize **Countdown** arithmetic puzzles (`src/data/generate_countdown.py`, `seed=42`) using bottom-up expression trees over positive integers with `{+, -, *, /}` (exact integer division only, positive intermediates). Every problem requires reasoning inside `<think>...</think>` followed by a single arithmetic expression inside `<answer>...</answer>`.

| Split | Rows | `k` (numbers) | Target Range | Purpose |
|---|---:|---|---|---|
| `train_sft` | 1,500 | `{3, 4}` (ID) | `[10, 100]` | `M1` LoRA-SFT |
| `train_rl` | 2,000 | `{3, 4}` (ID) | `[10, 100]` | `M2–M5` GRPO rollouts |
| `val` | 200 | `{3, 4}` (ID) | `[10, 100]` | SFT validation loss |
| `test_id` | 300 | `{3, 4}` (ID) | `[10, 100]` | Held-out ID exam |
| `test_ood` | 300 | `{5}` (OOD) | `[50, 250]` | Held-out OOD exam |

Canonical keys `(tuple(sorted(numbers)), target)` enforce permutation-invariant uniqueness. Our independent audit (`src/data/audit_dataset.py`) confirmed **0 internal duplicates**, **0 cross-split overlaps across all 10 pairs**, strict ID/OOD `k` disjointness, and **4,300/4,300 gold traces verified `1.1`**.

### 3.2 Deterministic AST Verifier & Spurious Control
`src/verifier/countdown.py` avoids `eval()` completely:
1. Validates exactly one non-empty `<think>...</think>` and one non-empty `<answer>...</answer>` (`+0.1` format reward).
2. Rejects `=`, syntax errors, booleans, floats, unary ops, calls, variables, `**`, `//`, and `%`.
3. Enforces multiset number usage (`collections.Counter`) against the given inputs.
4. Evaluates with exact `fractions.Fraction` arithmetic (`+1.0` correctness reward if equal to target).
5. All **12/12** unit and reward-hacking tests pass (`tests/test_verifier.py`).

For **`M5_stable`**, `compute_spurious_reward()` preserves the real `+0.1` format check and replaces correctness with a deterministic SHA-256 coin flip (`0` or `1`) from `(seed=1234, problem_id, completion)`.

### 3.3 Models, Optimization & Fairness Controls
All runs share `Qwen/Qwen2.5-1.5B`, `seed=42`, identical prompts (`System / User / Assistant:`), LoRA (`r=16, alpha=32, dropout=0.05`, all 7 attention/MLP projections; `18,464,768` trainable params = `1.1820%`), `max_new_tokens=384`, `torch.float16` (native T4 precision), `G=6` rollouts/step, `ppo_epochs=2`, `clip_epsilon=0.2`, and `250` RL steps (`src/train/grpo.py`). For `M3–M5`, the `M1` LoRA adapter is merged once into the frozen base weights so `model.disable_adapter()` supplies the exact `M1` reference log-probabilities with zero extra VRAM. Gradient checkpointing (`use_reentrant=False`) eliminates T4 OOMs.

- **Vanilla GRPO (`M2_stable`, `M3`, `M3_stable`, `M5_stable`):** advantage $A_i = (r_i - \mu)/(\sigma + 10^{-6})$, loss normalized by sequence length $|o_i|$.
- **Dr. GRPO (`M4_stable`):** advantage $A_i = r_i - \mu$, loss normalized by constant $L = \text{max\_new\_tokens}$.

---

## 4. Main Results

![Greedy pass@1 with Wilson 95% CIs](../results/figures/fig1_greedy_accuracy_ci.png)

### Table 1: Main Evaluation Results (`n = 300` problems/split; `n_samples = 8`, `T = 0.8`)

| Model | ID Greedy [95% CI] | ID `p@1` (S) | ID `p@8` (S) | ID Tok (OK/W) | OOD Greedy [95% CI] | OOD `p@1` (S) | OOD `p@8` (S) | OOD Tok (OK/W) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `M0` Base | `0.0%` [0.0, 1.3] | 1.0% | 8.0% | 0.0 / 12.0 | `0.0%` [0.0, 1.3] | 0.1% | 0.7% | 0.0 / 12.0 |
| `M1` LoRA-SFT | `40.3%` [34.9, 46.0] | 27.9% | **73.7%** | 78.2 / 97.7 | `4.3%` [2.5, 7.3] | 4.0% | 21.0% | 115.7 / 130.1 |
| `M2_stable` Base→GRPO | `0.0%` [0.0, 1.3] | 0.0% | 0.0% | 0.0 / 12.0 | `0.0%` [0.0, 1.3] | 0.0% | 0.0% | 0.0 / 12.0 |
| `M3` GRPO (`5e-5`) | `32.0%` [27.0, 37.5] | 14.8% | 28.3% | 71.7 / 129.9 | `0.7%` [0.2, 2.4] | 0.0% | 0.3% | 96.0 / 178.7 |
| **`M3_stable` GRPO (`5e-6`)** | **`52.3%`** [46.7, 57.9] | **46.8%** | 71.0% | 78.8 / 99.5 | **`7.0%`** [4.6, 10.5] | **6.5%** | **22.7%** | 113.6 / 133.7 |
| **`M4_stable` Dr. GRPO (`5e-6`)** | `51.0%` [45.4, 56.6] | 40.6% | 72.0% | 78.3 / **95.5** | `6.7%` [4.4, 10.1] | 5.6% | 19.7% | 114.8 / **129.1** |
| `M5_stable` Spurious (`5e-6`) | `40.3%` [34.9, 46.0] | 27.8% | 72.7% | 77.3 / 94.4 | `5.0%` [3.1, 8.1] | 2.9% | 18.0% | 116.1 / 122.7 |

### Table 2: Two-Sided Fisher's Exact Tests on Greedy `pass@1` (`n = 300` per split)

| Comparison | `test_id` (`k_a vs k_b`, Δ, `p`) | `test_ood` (`k_a vs k_b`, Δ, `p`) |
|---|---|---|
| `M3_stable` vs. `M1` (SFT) | `157 vs 121` (`+12.00 pp`, **`p = 0.0041 **`**) | `21 vs 13` (`+2.67 pp`, `p = 0.216 ns`) |
| `M4_stable` vs. `M1` (SFT) | `153 vs 121` (`+10.67 pp`, **`p = 0.0110 *`**) | `20 vs 13` (`+2.33 pp`, `p = 0.283 ns`) |
| `M3_stable` vs. `M4_stable` (Gap B) | `157 vs 153` (`+1.33 pp`, `p = 0.806 ns`) | `21 vs 20` (`+0.33 pp`, `p = 1.000 ns`) |
| `M3_stable` vs. `M5_stable` (Gap A) | `157 vs 121` (`+12.00 pp`, **`p = 0.0041 **`**) | `21 vs 15` (`+2.00 pp`, `p = 0.390 ns`) |
| `M4_stable` vs. `M5_stable` (Gap A) | `153 vs 121` (`+10.67 pp`, **`p = 0.0110 *`**) | `20 vs 15` (`+1.67 pp`, `p = 0.486 ns`) |
| `M5_stable` vs. `M1` (SFT) | `121 vs 121` (`+0.00 pp`, `p = 1.000 ns`) | `15 vs 13` (`+0.67 pp`, `p = 0.847 ns`) |
| `M3_stable` (`5e-6`) vs. `M3` (`5e-5`) | `157 vs 96` (`+20.33 pp`, **`p = 6.4e-7 ***`**) | `21 vs 2` (`+6.33 pp`, **`p = 4.9e-5 ***`**) |
| `M3_stable` vs. `M2_stable` (Base+RL) | `157 vs 0` (`+52.33 pp`, **`p = 6.1e-60 ***`**) | `21 vs 0` (`+7.00 pp`, **`p = 6.6e-7 ***`**) |

![Unbiased pass@k curves](../results/figures/fig2_pass_at_k_curves.png)

---

## 5. Analysis of Training Dynamics & Failure Modes

![GRPO training dynamics](../results/figures/fig3_grpo_training_dynamics.png)
![Sampled error modes](../results/figures/fig4_error_modes_sampled.png)

1. **Gap C — SFT Warmup & Step-Size Stability Are Both Mandatory:**
   - `M2_stable` (`Base → GRPO`) suffered `233/250` zero-variance steps and converged within `50` steps onto a 12-token placeholder echo (`fmt: 0.823 → 1.000`, `tok: 63.7 → 13.0`), earning `+0.1` format reward while wiping out `M0`'s latent `8.0%` ID `pass@8` to `0.0%`.
   - `M3` (`lr=5e-5, kl_beta=0.02`) rose in-training (`25.7% → 38.0%`) while KL exploded `7×` (`0.0218 → 0.1583`, peaking near `0.75` late in training). Held-out `syntax_error` spiked from `2 → 1,426` (ID) and `34 → 1,701` (OOD) via hallucinated outputs like `<answer>(Step 2 + Step 3)</answer>`.
   - Lowering LR `10×` (`5e-6`) and tightening KL `2.5×` (`0.05`) in `M3_stable` cut end-of-training KL **`42×`** (`0.0038`), cut ID `syntax_error` **`1,426 → 1`**, and raised greedy accuracy by **`+20.3 pp`** (`p = 6.4e-7`).

2. **Gap B — Dr. GRPO Improves Efficiency & Rule Compliance Without Accuracy Loss:**
   - `M4_stable` tied `M3_stable` on greedy accuracy (`51.0%` vs `52.3%` ID, `6.7%` vs `7.0%` OOD) while producing shorter wrong outputs on every split/mode (`−4.1` tokens ID greedy, `−4.6` tokens OOD greedy) and slashing OOD `invalid_numbers_used` by **`22.8%`** (`1,217 → 940`), achieving `100%` OOD greedy format compliance.

3. **Gap A — Real Verification Drives Gains; ID Shows `pass@1 → pass@8` Crossover:**
   - In the low-clipping regime (`clip_frac = 0.0000–0.0001`), `M5_stable`'s coin-flip reward produced `0.0 pp` ID greedy gain (`p = 1.000`) and *hurt* OOD sampled `pass@1` (`2.9%` vs. `M1`'s `4.0%`). This refines *Spurious Rewards* (Shao et al., 2025): without clipping bias, random rewards do not produce free reasoning gains on `Qwen2.5-1.5B`.
   - On `test_id`, `M3_stable` reproduced the `pass@k` crossover of Yue et al. (2025): `+18.8 pp` over `M1` at sampled `pass@1` (`46.8%` vs. `27.9%`), narrowing to `−2.7 pp` at `pass@8` (`71.0%` vs. `73.7%`). On `test_ood`, however, `M3_stable` outperformed `M1` at every `k ∈ {1, 2, 4, 8}` (`22.7%` vs. `21.0%` at `k=8`).

---

## 6. Limitations

Key caveats (expanded in [`LIMITATIONS.md`](LIMITATIONS.md)): (i) single seed (`seed=42`) due to free-tier GPU quotas; (ii) single model family (`Qwen/Qwen2.5-1.5B`); (iii) single synthetic task (Countdown); (iv) conservative unpaired Fisher's exact tests (`_preds.jsonl` omitted from Git), leaving the `+2.67 pp` `test_ood` greedy gain underpowered at `n=300` (`p = 0.216`); and (v) near-zero clipping (`clip_frac ≈ 0`) in stable runs.

---

## 7. Conclusion

On `Qwen/Qwen2.5-1.5B` under a free-T4 LoRA budget, RLVR with GRPO **genuinely works** — delivering a statistically significant `+12.0 pp` ID greedy `pass@1` gain (`p = 0.0041`) over SFT and `+12.0 pp` over a random-reward control (`p = 0.0041`) — **but only when paired with SFT warmup and conservative KL-regularized step sizes**. Vanilla GRPO edges out Dr. GRPO slightly on raw accuracy (non-significant), while Dr. GRPO produces shorter wrong answers and `22.8%` fewer OOD rule violations. Every script, config, audit report, metric JSON, and figure is released openly at `https://github.com/Amankhan1009/rlvr-micro`.

---

## References

1. Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
2. DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948).
3. Chu, T., Zhai, Y., Yang, J., Tong, S., Xie, S., Schuurmans, D., Le, Q. V., Levine, S., & Ma, Y. (2025). *SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training*. ICML / [arXiv:2501.17161](https://arxiv.org/abs/2501.17161).
4. Xie, T., et al. (2025). *Logic-RL: Unleashing LLM Reasoning with Rule-Based Reinforcement Learning*. [arXiv:2502.14768](https://arxiv.org/abs/2502.14768).
5. Yu, Q., et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476).
6. Liu, Z., et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective*. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).
7. Yue, Y., Huang, G., et al. (2025). *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* NeurIPS / [arXiv:2504.13837](https://arxiv.org/abs/2504.13837).
8. Shao, R., et al. (2025). *Spurious Rewards: Rethinking Training Signals in RLVR*. ICML / [arXiv:2506.10947](https://arxiv.org/abs/2506.10947).
