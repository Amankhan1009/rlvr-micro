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
- **Phases 1–7 Complete:** Literature review, research design, repo/config, 4,300-row zero-leakage dataset audit (`0` overlaps, `0` gold failures), AST verifier (`12/12` tests passing), **`M0` (Base)** evaluated, and **`M1` (LoRA-SFT)** trained & evaluated (`test_id` greedy `40.3%`, `pass@8` `73.7%`; `test_ood` greedy `4.3%`, `pass@8` `21.0%`).
- **Phase 8 In Progress:** Unified GRPO trainer built (`src/train/grpo.py`). Two vanilla `SFT → GRPO` runs complete:
  - **`M3` (`lr=5e-5, kl_beta=0.02`):** Policy drift (`KL: 0.0218 → 0.1583`) caused collapse (`32.0%` ID, `0.7%` OOD, `syntax_error`: `1,426` ID sampled).
  - **`M3_stable` (`lr=5e-6, kl_beta=0.05`):** Beat `M1` cleanly — **`52.3%` ID greedy** (`+12.0 pts`), **`7.0%` OOD greedy** (`+2.7 pts`, `1.62×`), **`100.0%` ID format OK**, **`1` ID sampled `syntax_error`**, and reproduced the ID **`pass@1 → pass@8` crossover** (`46.8%` vs `27.9%` at `k=1`, `71.0%` vs `73.7%` at `k=8`).
  - **`M4_stable` (`Dr. GRPO`, `lr=5e-6, kl_beta=0.05`):** Matched accuracy (`51.0%` ID, `6.7%` OOD, `100%` OOD greedy format OK) with **shorter wrong answers** on both splits (`95.5` vs `99.5` ID, `129.1` vs `133.7` OOD) and **`23%` fewer OOD `invalid_numbers_used` errors** (`940` vs `1,217`).
  - Pending: **`M5_stable` (`Spurious Control`)**, **`M2` (`Base → GRPO`)**.

See [`docs/MILESTONES.md`](docs/MILESTONES.md), [`docs/RESULTS.md`](docs/RESULTS.md), and [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) for verified metrics and findings.