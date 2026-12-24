# Results Directory Index

All verified evaluation summaries, training logs, and dataset audits for **`rlvr-micro`**, organized by model run.

## Dataset Audit
- [`metrics/dataset_audit.json`](metrics/dataset_audit.json) — 4,300 unique Countdown puzzles, `0` internal duplicates, `0` cross-split overlaps (all 10 pairs), `4,300 / 4,300` gold answers verified.

## Per-Model Metric Folders

| Run ID | Model Folder | ID Greedy `pass@1` | OOD Greedy `pass@1` | Files |
|---|---|---:|---:|---|
| **`M0` Base** | [`metrics/m0_base/`](metrics/m0_base/) | `0.000` (`0/300`) | `0.000` (`0/300`) | [`test_id`](metrics/m0_base/m0_base_test_id.json) · [`test_ood`](metrics/m0_base/m0_base_test_ood.json) |
| **`M1` LoRA-SFT** | [`metrics/m1_sft/`](metrics/m1_sft/) | `0.403` (`121/300`) | `0.043` (`13/300`) | [`train_log`](metrics/m1_sft/m1_sft_train_log.json) · [`test_id`](metrics/m1_sft/m1_sft_test_id.json) · [`test_ood`](metrics/m1_sft/m1_sft_test_ood.json) |
| **`M2_stable` Base → GRPO** | [`metrics/m2_base_grpo_stable/`](metrics/m2_base_grpo_stable/) | `0.000` (`0/300`) | `0.000` (`0/300`) | [`train_log`](metrics/m2_base_grpo_stable/m2_base_grpo_stable_train_log.json) · [`test_id`](metrics/m2_base_grpo_stable/m2_base_grpo_stable_test_id.json) · [`test_ood`](metrics/m2_base_grpo_stable/m2_base_grpo_stable_test_ood.json) |
| **`M3` SFT → GRPO (`lr=5e-5`)** | [`metrics/m3_sft_grpo/`](metrics/m3_sft_grpo/) | `0.320` (`96/300`) | `0.007` (`2/300`) | [`train_log`](metrics/m3_sft_grpo/m3_sft_grpo_train_log.json) · [`test_id`](metrics/m3_sft_grpo/m3_sft_grpo_test_id.json) · [`test_ood`](metrics/m3_sft_grpo/m3_sft_grpo_test_ood.json) |
| **`M3_stable` SFT → GRPO (`lr=5e-6`)** | [`metrics/m3_sft_grpo_stable/`](metrics/m3_sft_grpo_stable/) | **`0.523`** (`157/300`) | **`0.070`** (`21/300`) | [`train_log`](metrics/m3_sft_grpo_stable/m3_sft_grpo_stable_train_log.json) · [`test_id`](metrics/m3_sft_grpo_stable/m3_sft_grpo_stable_test_id.json) · [`test_ood`](metrics/m3_sft_grpo_stable/m3_sft_grpo_stable_test_ood.json) |
| **`M4_stable` SFT → Dr. GRPO (`lr=5e-6`)** | [`metrics/m4_sft_dr_grpo_stable/`](metrics/m4_sft_dr_grpo_stable/) | `0.510` (`153/300`) | `0.067` (`20/300`) | [`train_log`](metrics/m4_sft_dr_grpo_stable/m4_sft_dr_grpo_stable_train_log.json) · [`test_id`](metrics/m4_sft_dr_grpo_stable/m4_sft_dr_grpo_stable_test_id.json) · [`test_ood`](metrics/m4_sft_dr_grpo_stable/m4_sft_dr_grpo_stable_test_ood.json) |
| **`M5_stable` SFT → Spurious (`lr=5e-6`)** | [`metrics/m5_sft_spurious_stable/`](metrics/m5_sft_spurious_stable/) | `0.403` (`121/300`) | `0.050` (`15/300`) | [`train_log`](metrics/m5_sft_spurious_stable/m5_sft_spurious_stable_train_log.json) · [`test_id`](metrics/m5_sft_spurious_stable/m5_sft_spurious_stable_test_id.json) · [`test_ood`](metrics/m5_sft_spurious_stable/m5_sft_spurious_stable_test_ood.json) |

## Figures (Generated in Phase 10)
- [`figures/fig1_greedy_accuracy_ci.png`](figures/fig1_greedy_accuracy_ci.png) ([PDF](figures/fig1_greedy_accuracy_ci.pdf)) — Greedy `pass@1` with exact Wilson 95% CIs (`n = 300`).
- [`figures/fig2_pass_at_k_curves.png`](figures/fig2_pass_at_k_curves.png) ([PDF](figures/fig2_pass_at_k_curves.pdf)) — Unbiased `pass@k` curves (`k ∈ {1, 2, 4, 8}`) highlighting the ID crossover.
- [`figures/fig3_grpo_training_dynamics.png`](figures/fig3_grpo_training_dynamics.png) ([PDF](figures/fig3_grpo_training_dynamics.pdf)) — Smoothed accuracy, KL drift, and completion length across all 5 RL runs.
- [`figures/fig4_error_modes_sampled.png`](figures/fig4_error_modes_sampled.png) ([PDF](figures/fig4_error_modes_sampled.pdf)) — Stacked verifier error-mode shares (`n = 2,400` per split).

## Aggregate Tables
- [`metrics/summary_table.csv`](metrics/summary_table.csv) — Flat CSV of all 7 models × 2 splits.
- [`metrics/statistical_summary.json`](metrics/statistical_summary.json) — Wilson 95% CIs and two-sided Fisher's exact tests.

## Related Documentation
- [`../docs/RESULTS.md`](../docs/RESULTS.md) — Full ID/OOD comparison tables and training-curve summaries.
- [`../docs/ERROR_ANALYSIS.md`](../docs/ERROR_ANALYSIS.md) — Verifier error breakdowns and qualitative failure quotes.
- [`../README.md`](../README.md) — Back to repository root.
