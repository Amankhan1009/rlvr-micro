# Dataset Card — Synthetic Countdown (`rlvr-micro`)

## Overview
- **Task:** Countdown arithmetic synthesis. Given `k` positive integers and a target integer, produce a valid arithmetic expression using `+ - * /` (each given number used at most once) inside `<think>...</think><answer>...</answer>`.
- **Generator:** `src/data/generate_countdown.py` (`seed=42`, bottom-up tree construction guaranteeing exact positive integer solvability).
- **Contamination Risk:** **Zero pretraining leakage** (all puzzles synthesized programmatically).
- **Audit Report:** [`results/metrics/dataset_audit.json`](../results/metrics/dataset_audit.json)

## Splits (Verified Disjoint by Canonical Key `(sorted_numbers, target)`)

| Split | Rows | `num_count` (`k`) | Target Range | Purpose | Internal Dupes | Gold Verified OK |
|---|---:|---|---|---|---:|---:|
| `train_sft` | 1,500 | `[3, 4]` (ID) | `[10, 100]` | `M1` LoRA-SFT training | 0 | 1,500 / 1,500 |
| `train_rl` | 2,000 | `[3, 4]` (ID) | `[10, 100]` | `M2–M5` GRPO rollouts | 0 | 2,000 / 2,000 |
| `val` | 200 | `[3, 4]` (ID) | `[10, 100]` | Validation loss monitoring | 0 | 200 / 200 |
| `test_id` | 300 | `[3, 4]` (ID) | `[10, 100]` | Held-out ID evaluation | 0 | 300 / 300 |
| `test_ood` | 300 | `[5]` (OOD) | `[50, 250]` | Held-out OOD evaluation | 0 | 300 / 300 |

- **Total unique canonical puzzles:** `4,300`
- **Cross-split overlaps (all 10 pairs):** `0`
- **ID vs. OOD `num_count` disjoint:** `True`
- **Gold trace verifier failures:** `0`