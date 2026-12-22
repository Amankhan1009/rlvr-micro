# Experiment Design

## Unified Research Question
> On small open LLMs (`Qwen/Qwen2.5-1.5B`) under a fixed LoRA compute budget, how much of GRPO's reasoning gain reflects genuine, generalizable learning versus format alignment, optimization bias, or pre-existing model priors?

## Hypotheses
- **H1 (Warmup — Gap C):** `SFT → GRPO` (`M3`) achieves higher ID accuracy and fewer format failures than `Base → GRPO` (`M2`) under the same RL step budget; `LoRA-SFT` (`M1`) degrades more sharply on OOD than GRPO.
- **H2 (Length Bias — Gap B):** `SFT → Dr. GRPO` (`M4`) produces shorter mean completions (especially on wrong answers) and equal or better token efficiency than vanilla `SFT → GRPO` (`M3`).
- **H3 (Boundary Sharpening — Gap A):** RLVR boosts `pass@1` strongly over `M0`, while `M0`/`M1` remain competitive or higher at larger `k` if RL narrows diversity.
- **H4 (Spurious Control — Gap A):** `M5` (random correctness reward + real format reward) may show non-zero gains over `M0`/`M1` on Qwen2.5-1.5B, but strictly below `M3` on OOD if genuine verification matters.

## Controlled Experimental Matrix
All runs share `configs/base.yaml` (`seed=42`, `Qwen/Qwen2.5-1.5B`, LoRA `r=16, alpha=32, dropout=0.05`, identical splits, identical prompt format, `max_new_tokens=384`, identical AST verifier):

| ID | Run Name | Starts From | Training Loss | Reward Signal | Primary Gap(s) |
|---|---|---|---|---|---|
| `M0` | `m0_base` | Pretrained | — | — | Anchor & `pass@k` baseline |
| `M1` | `m1_sft` | `M0` | Cross-entropy (completion-only) | Gold trajectories | Gap C (imitation baseline) |
| `M2` | `m2_base_grpo` | `M0` | Vanilla GRPO | Real (`format + correct`) | Gap C (pure RL) |
| `M3` | `m3_sft_grpo` | `M1` | Vanilla GRPO | Real (`format + correct`) | Hub run (Gaps A, B, C) |
| `M4` | `m4_sft_dr_grpo` | `M1` | Dr. GRPO (no std/len norm) | Real (`format + correct`) | Gap B (bias ablation) |
| `M5` | `m5_sft_spurious` | `M1` | Vanilla GRPO | Deterministic random 0/1 + format | Gap A (control audit) |

## Compute Split
- **Local (Mac M5, 16GB):** Dataset generation, leakage audit, AST verifier, `pytest`, statistical analysis, plotting, documentation.
- **Cloud (Free Google Colab T4 / Kaggle T4×2):** GPU evaluation (`M0–M5`) and LoRA training (`M1–M5`).