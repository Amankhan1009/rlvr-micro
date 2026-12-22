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
- **Phases 1–6 Complete:** Literature review, research design, repo/config, 4,300-row zero-leakage dataset audit (`0` overlaps, `0` gold failures), AST verifier (`12/12` tests passing), and **`M0` (Base `Qwen/Qwen2.5-1.5B`)** evaluated on `test_id` (`n=300`) and `test_ood` (`n=300`).
- **Next:** Phase 7 — `M1` (LoRA-SFT baseline).

See [`docs/MILESTONES.md`](docs/MILESTONES.md) and [`docs/RESULTS.md`](docs/RESULTS.md) for live progress and verified metrics.