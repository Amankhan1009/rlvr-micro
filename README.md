# rlvr-micro

**Empirical study of Reinforcement Learning with Verifiable Rewards (GRPO) on small open language models (`Qwen2.5-1.5B`) under a fixed, modest LoRA compute budget.**

We test where RLVR reasoning gains *actually* come from by combining three controlled comparisons on a zero-leakage synthetic **Countdown** arithmetic task (ID: 3–4 numbers → OOD: 5 numbers):

1. **Warmup (Gap C):** `Base` vs. `LoRA-SFT` vs. `Base → GRPO` vs. `SFT → GRPO`
2. **Optimization / Length Bias (Gap B):** Vanilla `GRPO` vs. unbiased `Dr. GRPO`
3. **Reward Signal & Boundary Audit (Gap A):** True verifiable reward vs. spurious random reward (`M5`), plus `pass@1` vs. `pass@8` curves

## Repository Structure

```text
configs/base.yaml                # Single source-of-truth config for M0-M5
src/data/generate_countdown.py   # Guaranteed-solvable Countdown generator
src/data/audit_dataset.py        # Zero-leakage + gold-answer verifier audit
src/verifier/countdown.py        # Safe AST + Fraction verifier + M5 control
src/eval/metrics.py              # Unbiased pass@k + length-split metrics
src/eval/evaluate.py             # Unified GPU evaluation runner (M0-M5)
src/train/                       # SFT & GRPO training scripts (Phase 7-8)
tests/test_verifier.py           # 12 pytest unit & reward-hacking tests
notebooks/                       # Reproducible Colab/Kaggle notebooks
results/metrics/                 # Tracked JSON summaries & audit reports
docs/                            # Research docs, logs, results, error analysis
```

## Quick Reproduction (Local CPU Checks)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --only-binary=:all: -r requirements-local.txt
python -m src.data.generate_countdown
python -m pytest -v tests/test_verifier.py
python -m src.data.audit_dataset
```

## Current Status
- **Phases 1–9 Complete (All 7 Runs Finished & Verified!):**
  - **`M0` (Base):** `0.0%` greedy / `8.0%` `pass@8` (ID); `0.0%` greedy / `0.7%` `pass@8` (OOD) — echoed `...` placeholder.
  - **`M1` (LoRA-SFT):** `40.3%` greedy / `73.7%` `pass@8` (ID); `4.3%` greedy / `21.0%` `pass@8` (OOD).
  - **`M2_stable` (Base → GRPO, no SFT):** `0.0%` ID & OOD — reward-hacked `+0.1` format (`2,397/2,400` 12-token echoes).
  - **`M3` (`lr=5e-5` instability ablation):** `32.0%` ID / `0.7%` OOD — KL drift (`0.0218 → 0.1583`) caused `1,426` ID `syntax_error`s.
  - **`M3_stable` (Vanilla GRPO, `lr=5e-6`):** **`52.3%` ID greedy** (`+12.0 pts`), **`7.0%` OOD greedy** (`1.62×`), ID **`pass@1 → pass@8` crossover**.
  - **`M4_stable` (Dr. GRPO, `lr=5e-6`):** `51.0%` ID / `6.7%` OOD — shorter wrong answers & **`−22.8%` OOD rule violations** (`940` vs `1,217`).
  - **`M5_stable` (Spurious coin-flip control):** `40.3%` ID greedy (`+0.0 pts` vs `M1`), `2.9%` OOD sampled (`< M1`) — proves real verifier drove RLVR gains.
- **Next:** Phase 10 — Statistical analysis (95% bootstrap CIs, paired McNemar's test) & publication-quality figures.

See [`docs/MILESTONES.md`](docs/MILESTONES.md), [`docs/RESULTS.md`](docs/RESULTS.md), and [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) for verified metrics and findings.