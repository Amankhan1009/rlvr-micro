# Experiment Results (Verified Only)

All numbers below come directly from tracked JSON summaries in `results/metrics/`.

## `test_id` (`n = 300`, 3–4 numbers, target `[10, 100]`, `n_samples = 8`, `T = 0.8`)

| Model | Greedy `pass@1` | Sampled `pass@1` | `pass@2` | `pass@4` | `pass@8` | Format OK (Sampled) | Tokens (All / OK / Wrong) | Truncated |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`M0` Base** | **0.000** | 0.010 | 0.020 | 0.040 | 0.080 | 0.212 | 249.9 / 127.5 / 251.2 | 0.415 |
| `M1` LoRA-SFT | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `M2` Base → GRPO | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `M3` SFT → GRPO | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `M4` SFT → Dr. GRPO | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `M5` SFT → Spurious | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

## `test_ood` (`n = 300`, 5 numbers, target `[50, 250]`, `n_samples = 8`, `T = 0.8`)

| Model | Greedy `pass@1` | Sampled `pass@1` | `pass@2` | `pass@4` | `pass@8` | Format OK (Sampled) | Tokens (All / OK / Wrong) | Truncated |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`M0` Base** | **0.000** | 0.001 | 0.002 | 0.003 | 0.007 | 0.212 | 266.1 / 274.5 / 266.1 | 0.498 |
| `M1` LoRA-SFT | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `M2` Base → GRPO | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `M3` SFT → GRPO | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `M4` SFT → Dr. GRPO | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `M5` SFT → Spurious | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

*(Source files: [`m0_base_test_id.json`](../results/metrics/m0_base_test_id.json), [`m0_base_test_ood.json`](../results/metrics/m0_base_test_ood.json).)*