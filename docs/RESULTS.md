# Experiment Results (Verified Only)

All numbers below come directly from tracked JSON summaries in `results/metrics/`.

## `test_id` (`n = 300`, 3–4 numbers, target `[10, 100]`, `n_samples = 8`, `T = 0.8`)

| Model | Greedy `pass@1` | Sampled `pass@1` | `pass@2` | `pass@4` | `pass@8` | Format OK (Sampled) | Tokens (All / OK / Wrong) | Truncated |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`M0` Base** | **0.000** | 0.010 | 0.020 | 0.040 | 0.080 | 0.212 | 249.9 / 127.5 / 251.2 | 0.415 |
| **`M1` LoRA-SFT** | **0.403** | 0.279 | 0.438 | 0.600 | 0.737 | 1.000 | 92.1 / 76.5 / 98.2 | 0.000 |
| **`M2_stable` Base → GRPO (`lr=5e-6`)** | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.999 | 12.0 / 0.0 / 12.0 | 0.000 |
| **`M3` SFT → GRPO (`lr=5e-5`)** | 0.320 | 0.148 | 0.197 | 0.241 | 0.283 | 0.890 | 70.2 / 68.7 / 70.5 | 0.005 |
| **`M3_stable` SFT → GRPO (`lr=5e-6`)** | **0.523** | **0.468** | **0.580** | **0.661** | 0.710 | **1.000** | 89.1 / 78.5 / 98.3 | **0.000** |
| **`M4_stable` SFT → Dr. GRPO (`lr=5e-6`)** | 0.510 | 0.406 | 0.544 | 0.650 | 0.720 | **1.000** | **88.8** / 77.6 / **96.4** | **0.000** |
| **`M5_stable` SFT → Spurious (`lr=5e-6`)** | 0.403 | 0.278 | 0.431 | 0.590 | 0.727 | **1.000** | 89.6 / 76.3 / 94.7 | **0.000** |

## `test_ood` (`n = 300`, 5 numbers, target `[50, 250]`, `n_samples = 8`, `T = 0.8`)

| Model | Greedy `pass@1` | Sampled `pass@1` | `pass@2` | `pass@4` | `pass@8` | Format OK (Sampled) | Tokens (All / OK / Wrong) | Truncated |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`M0` Base** | **0.000** | 0.001 | 0.002 | 0.003 | 0.007 | 0.212 | 266.1 / 274.5 / 266.1 | 0.498 |
| **`M1` LoRA-SFT** | 0.043 | 0.040 | 0.074 | 0.131 | 0.210 | **1.000** | 131.2 / 117.1 / 131.8 | **0.000** |
| **`M2_stable` Base → GRPO (`lr=5e-6`)** | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.999 | 12.4 / 0.0 / 12.4 | 0.000 |
| **`M3` SFT → GRPO (`lr=5e-5`)** | 0.007 | 0.000 | 0.001 | 0.002 | 0.003 | 0.827 | 81.0 / 74.0 / 81.0 | 0.011 |
| **`M3_stable` SFT → GRPO (`lr=5e-6`)** | **0.070** | **0.065** | **0.106** | **0.160** | **0.227** | 0.997 | 129.6 / 112.5 / 130.8 | 0.003 |
| **`M4_stable` SFT → Dr. GRPO (`lr=5e-6`)** | 0.067 | 0.056 | 0.094 | 0.142 | 0.197 | 0.997 | **128.1** / 113.0 / **129.0** | 0.003 |
| **`M5_stable` SFT → Spurious (`lr=5e-6`)** | 0.050 | 0.029 | 0.055 | 0.103 | 0.180 | **1.000** | 123.4 / 111.7 / 123.8 | **0.000** |

## Exact Greedy Breakdown (Supplementary)

| Model | Split | Greedy `pass@1` (`correct/300`) | Greedy Format OK | Greedy Truncated | Greedy Mean Tokens (All / OK / Wrong) |
|---|---|---:|---:|---:|---|
| `M0` Base | `test_id` | 0.000000 (`0/300`) | 1.000000 | 0.000000 | 12.00 / 0.00 / 12.00 |
| `M0` Base | `test_ood` | 0.000000 (`0/300`) | 1.000000 | 0.000000 | 12.00 / 0.00 / 12.00 |
| `M1` LoRA-SFT | `test_id` | 0.403333 (`121/300`) | 1.000000 | 0.000000 | 89.85 / 78.23 / 97.70 |
| `M1` LoRA-SFT | `test_ood` | 0.043333 (`13/300`) | 1.000000 | 0.000000 | 129.51 / 115.69 / 130.13 |
| `M2_stable` Base → GRPO (`lr=5e-6`) | `test_id` | 0.000000 (`0/300`) | 1.000000 | 0.000000 | 12.00 / 0.00 / 12.00 |
| `M2_stable` Base → GRPO (`lr=5e-6`) | `test_ood` | 0.000000 (`0/300`) | 1.000000 | 0.000000 | 12.00 / 0.00 / 12.00 |
| `M3` SFT → GRPO (`lr=5e-5`) | `test_id` | 0.320000 (`96/300`) | 0.870000 | 0.126667 | 111.26 / 71.68 / 129.88 |
| `M3` SFT → GRPO (`lr=5e-5`) | `test_ood` | 0.006667 (`2/300`) | 0.700000 | 0.296667 | 178.12 / 96.00 / 178.67 |
| `M3_stable` SFT → GRPO (`lr=5e-6`) | `test_id` | **0.523333 (`157/300`)** | 1.000000 | 0.000000 | 88.68 / 78.80 / 99.52 |
| `M3_stable` SFT → GRPO (`lr=5e-6`) | `test_ood` | **0.070000 (`21/300`)** | 0.996667 | 0.003333 | 132.27 / 113.57 / 133.68 |
| `M4_stable` SFT → Dr. GRPO (`lr=5e-6`) | `test_id` | 0.510000 (`153/300`) | 1.000000 | 0.000000 | **86.72** / 78.31 / **95.46** |
| `M4_stable` SFT → Dr. GRPO (`lr=5e-6`) | `test_ood` | 0.066667 (`20/300`) | **1.000000** | **0.000000** | **128.10** / 114.80 / **129.05** |
| `M5_stable` SFT → Spurious (`lr=5e-6`) | `test_id` | 0.403333 (`121/300`) | 1.000000 | 0.000000 | 87.50 / 77.31 / 94.39 |
| `M5_stable` SFT → Spurious (`lr=5e-6`) | `test_ood` | 0.050000 (`15/300`) | **1.000000** | **0.000000** | 122.32 / 116.13 / 122.65 |

## Training Summary (`M1`, `M2_stable`, `M3`, `M3_stable`, `M4_stable`, `M5_stable`)
- **`M1` LoRA-SFT** ([`m1_sft_train_log.json`](../results/metrics/m1_sft/m1_sft_train_log.json)): `2` epochs (`188` steps), `1,500` train / `200` val, `490.91s` (Colab T4), `val_loss`: **`0.721591` → `0.049922`**.
- **`M2_stable` Base → Vanilla GRPO (`lr=5e-6, kl_beta=0.05`)** ([`m2_base_grpo_stable_train_log.json`](../results/metrics/m2_base_grpo_stable/m2_base_grpo_stable_train_log.json)): `250` steps (`G=6`, `ppo_epochs=2`), `766.57s` (Kaggle T4×2, GPU 1), **`skipped_zero_var_steps = 233 / 250`** (`17` active updates). In-training trend:
  - Steps `1–50`: reward `0.082`, acc `0.000`, fmt `0.823`, tok `63.7`, KL `0.0133`, clip `0.0000`
  - Steps `51–150`: reward `0.100`, acc `0.000`, fmt `0.998`, tok `13.0`, KL `0.0010`, clip `0.0000`
  - Steps `151–250`: reward `0.100`, acc `0.000`, fmt `1.000`, tok `13.0`, KL `0.0000`, clip `0.0000`
- **`M3` SFT → Vanilla GRPO (`lr=5e-5, kl_beta=0.02`)** ([`m3_sft_grpo_train_log.json`](../results/metrics/m3_sft_grpo/m3_sft_grpo_train_log.json)): `250` steps (`G=6`, `ppo_epochs=2`), `3619.52s` (Kaggle T4×2, single GPU), **`skipped_zero_var_steps = 145 / 250`** (`105` active updates). In-training trend:
  - Steps `1–50`: reward `0.356`, acc `0.257`, fmt `0.993`, tok `109.2`, KL `0.0218`, clip `0.0033`
  - Steps `51–150`: reward `0.367`, acc `0.270`, fmt `0.975`, tok `107.2`, KL `0.0730`, clip `0.0030`
  - Steps `151–250`: reward `0.478`, acc `0.380`, fmt `0.977`, tok `95.4`, KL `0.1583`, clip `0.0112`
- **`M3_stable` SFT → Vanilla GRPO (`lr=5e-6, kl_beta=0.05`)** ([`m3_sft_grpo_stable_train_log.json`](../results/metrics/m3_sft_grpo_stable/m3_sft_grpo_stable_train_log.json)): `250` steps (`G=6`, `ppo_epochs=2`), `2629.66s` (Kaggle T4×2, single GPU), **`skipped_zero_var_steps = 102 / 250`** (`148` active updates). In-training trend:
  - Steps `1–50`: reward `0.377`, acc `0.277`, fmt `1.000`, tok `94.3`, KL `0.0005`, clip `0.0000`
  - Steps `51–150`: reward `0.435`, acc `0.335`, fmt `1.000`, tok `88.8`, KL `0.0025`, clip `0.0000`
  - Steps `151–250`: reward `0.570`, acc `0.470`, fmt `0.998`, tok `87.1`, KL `0.0038`, clip `0.0000`
- **`M4_stable` SFT → Dr. GRPO (`lr=5e-6, kl_beta=0.05`)** ([`m4_sft_dr_grpo_stable_train_log.json`](../results/metrics/m4_sft_dr_grpo_stable/m4_sft_dr_grpo_stable_train_log.json)): `250` steps (`G=6`, `ppo_epochs=2`), `2636.02s` (Colab T4, gradient checkpointing), **`skipped_zero_var_steps = 96 / 250`** (`154` active updates). In-training trend:
  - Steps `1–50`: reward `0.370`, acc `0.270`, fmt `1.000`, tok `97.8`, KL `0.0004`, clip `0.0000`
  - Steps `51–150`: reward `0.430`, acc `0.330`, fmt `0.997`, tok `91.6`, KL `0.0018`, clip `0.0000`
  - Steps `151–250`: reward `0.507`, acc `0.407`, fmt `1.000`, tok `87.8`, KL `0.0032`, clip `0.0000`
- **`M5_stable` SFT → Spurious Control (`lr=5e-6, kl_beta=0.05`)** ([`m5_sft_spurious_stable_train_log.json`](../results/metrics/m5_sft_spurious_stable/m5_sft_spurious_stable_train_log.json)): `250` steps (`G=6`, `ppo_epochs=2`, random coin-flip reward), `2745.14s` (Kaggle T4×2, GPU 0), **`skipped_zero_var_steps = 20 / 250`** (`230` active updates). In-training trend (fake coin-flip `acc`):
  - Steps `1–50`: reward `0.610`, fake_acc `0.510`, fmt `1.000`, tok `97.5`, KL `0.0005`, clip `0.0000`
  - Steps `51–150`: reward `0.575`, fake_acc `0.475`, fmt `1.000`, tok `88.7`, KL `0.0046`, clip `0.0001`
  - Steps `151–250`: reward `0.593`, fake_acc `0.493`, fmt `1.000`, tok `88.2`, KL `0.0022`, clip `0.0001`

*(All JSON sources indexed in [`results/README.md`](../results/README.md). Rounded `1.000` for `M5_stable` sampled Format OK is `0.999583`; rounded `0.000` for `M5_stable` sampled Truncated is `0.000417`; rounded `0.000` for `M2_stable` OOD sampled Truncated is `0.000417`.)*