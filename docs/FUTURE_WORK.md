# Future Work — Roadmap Toward `rlvr-micro` v2

`rlvr-micro` v1 is complete and archived as an open-access preprint ([Zenodo PDF DOI](https://doi.org/10.5281/zenodo.25612651) · [Code & Data DOI](https://doi.org/10.5281/zenodo.25612204)). This document outlines the highest-value extensions for a future **v2** aimed at peer-reviewed ML workshop submission (e.g., OpenReview workshops).

---

## 1. Priority Upgrades (Peer-Review Readiness)

### Multi-Seed Replication (`mean ± std`)
- **Gap in v1:** All runs use a single random seed (`seed=42`).
- **Plan:** Re-run the core comparison — `M1` (LoRA-SFT), `M3_stable` (vanilla GRPO), `M4_stable` (Dr. GRPO), and optionally `M5_stable` (spurious control) — on **`seed=43`** (and **`seed=44`** if compute allows).
- **Outcome:** Replace single-point scores with `mean ± std` across seeds and confirm that `M3_stable` / `M4_stable` gains over `M1` are consistent rather than seed-dependent.

### Cross-Family Model Validation (`Llama-3.2-1B`)
- **Gap in v1:** All experiments evaluate a single model family (`Qwen/Qwen2.5-1.5B`), which prior work notes can exhibit family-specific RLVR and spurious-reward dynamics.
- **Plan:** Run the same zero-leakage Countdown pipeline (`M1`, `M3_stable`, `M4_stable`, `M5_stable`) on **`meta-llama/Llama-3.2-1B`** (or an equivalent open ~1B model) with the identical LoRA configuration and verifier.
- **Outcome:** Test whether SFT-warmup necessity, `pass@1 → pass@8` crossover, Dr. GRPO rule compliance, and spurious-reward null effects generalize beyond Qwen2.5.

---

## 2. Secondary Methodological Extensions

- **Paired Statistical Tests:** Save or re-score per-problem prediction files (`_preds.jsonl`) alongside summary JSONs to run exact paired McNemar tests (tighter power than v1's conservative unpaired Fisher's exact tests), especially on `test_ood` (`n=300`).
- **Larger `test_ood` Evaluation Split:** Expand `test_ood` beyond `n=300` (e.g., `n=600–1,000`) to properly power the small observed OOD greedy gap (`7.0%` vs. `4.3%`).
- **Tighter `parse_tags` Guard for Pure RL (`M2`):** Reject literal placeholder echoes (`...`) inside `<think>`/`<answer>` format rewards to test whether `Base → GRPO` can learn real arithmetic once the trivial echo exploit is removed.
- **Clipping-Regime Ablation for `M5`:** Run `M5` (spurious reward) with larger step size / more `ppo_epochs` to induce non-trivial clipping and directly test clipping-bias amplification at `1.5B` scale.
- **Second Reasoning Task / Benchmark:** Evaluate whether the same findings transfer beyond synthetic Countdown (e.g., a small symbolic algebra or GSM-style subset).
- **Quantization Evaluation (Optional Phase 11):** Measure `FP16 → Q8 → Q4` accuracy retention on `M3_stable` and `M4_stable` for edge/local inference deployment.

---

## 3. Target Release & Venue Path

1. Complete Section 1 experiments (`seed=43` + `Llama-3.2-1B`) using the existing Colab/Kaggle training & eval scripts.
2. Re-run `src/analysis/analyze_results.py` and regenerate figures, tables, and `docs/paper.pdf` as **v2**.
3. Publish a new versioned Zenodo release / DOI and Hugging Face adapter subfolder(s).
4. Submit to an open ML workshop (e.g., via OpenReview — no student status or institutional affiliation required).
