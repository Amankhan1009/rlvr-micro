# Limitations

An honest accounting of methodological, statistical, and compute limitations in **`rlvr-micro`**.

## 1. Single Random Seed (`seed = 42`)
Each condition (`M0`–`M5_stable`) was trained with one random seed (`seed = 42`) due to free-tier GPU quotas (Google Colab T4 and Kaggle `T4 x2`). While within-split uncertainty is quantified via exact Wilson 95% confidence intervals (`n = 300`), training-run variance across seeds is not measured.

## 2. Single Model Family (`Qwen/Qwen2.5-1.5B`)
All experiments used `Qwen/Qwen2.5-1.5B`. As *Spurious Rewards* (Shao et al., 2025) demonstrated, Qwen2.5 models can exhibit distinct RLVR dynamics compared to Llama 3 or OLMo 2. Cross-family validation (e.g., `Llama-3.2-1B` or `SmolLM2-1.7B`) remains important future work.

## 3. Single Synthetic Task (Countdown Arithmetic)
Countdown provides zero pretraining contamination, 100% deterministic AST verification, and clean ID→OOD difficulty scaling (`k ∈ {3, 4}` → `k = 5`). However, gains on arithmetic synthesis may not generalize linearly to natural-language word problems, multi-step formal logic, or executable code generation.

## 4. Statistical Power on `test_ood` & Unpaired Testing
- Because raw per-problem prediction files (`_preds.jsonl`) were kept outside Git, significance tests use conservative **unpaired two-sided Fisher's exact tests** rather than paired McNemar's tests.
- On **`test_id`**, core comparisons are strongly significant (`M3_stable vs M1`: `p = 0.0041`, `M3_stable vs M5_stable`: `p = 0.0041`, `M4_stable vs M1`: `p = 0.0110`).
- On **`test_ood` (`n = 300`)**, the `+2.67 pp` greedy gain of `M3_stable` over `M1` (`21 vs 13`) is **not** statistically significant under unpaired Fisher's exact (`p = 0.216 ns`). Larger OOD evaluation sets (e.g., `n = 1,000+`) or paired tests are needed to confirm small OOD greedy differences.

## 5. `clip_frac ≈ 0` in Stable Runs
At `lr = 5e-6` and `kl_beta = 0.05`, `M3_stable`, `M4_stable`, and `M5_stable` exhibited near-zero clipping (`clip_frac = 0.0000–0.0001`). This explains why `M5_stable` showed zero spurious gain, refining *Spurious Rewards* (Shao et al., 2025) — however, it also means our study does not test high-clipping regimes under non-collapsing learning rates.

## 6. Format-Bonus Shortcut in `parse_tags`
`parse_tags` awarded `+0.1` for any non-empty `<think>...</think><answer>...</answer>` pair, allowing literal placeholder echoing (`...`) to earn `+0.1`. While our AST verifier strictly blocked correctness (`disallowed_node`), this loophole caused `M2_stable` (Base → GRPO) to collapse into format-reward hacking (`2,397 / 2,400` echoes). A follow-up rejecting `...` or setting `format_reward = 0.0` is a direct next experiment.

## 7. Quantization Slice Skipped
Optional Phase 11 (`FP16 → Q8 → Q4` accuracy/latency/memory benchmark) was omitted from this release to stay focused on post-training RLVR science.
