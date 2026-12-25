# rlvr-micro

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25612204.svg)](https://doi.org/10.5281/zenodo.25612204)
[![Preprint PDF DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25612651.svg)](https://doi.org/10.5281/zenodo.25612651)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-LoRA%20Adapters-yellow?logo=huggingface)](https://huggingface.co/zoro1005/rlvr-micro-qwen2.5-1.5b)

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

## Key Figures

![Greedy pass@1 with Wilson 95% CIs](results/figures/fig1_greedy_accuracy_ci.png)
![Unbiased pass@k curves](results/figures/fig2_pass_at_k_curves.png)
![GRPO training dynamics](results/figures/fig3_grpo_training_dynamics.png)
![Sampled error modes](results/figures/fig4_error_modes_sampled.png)

## Current Status
- **All Core Phases Complete (Phases 1–10, 12–13):**
  - **`M0` (Base):** `0.0%` greedy / `8.0%` `pass@8` (ID); `0.0%` greedy / `0.7%` `pass@8` (OOD) — echoed `...` placeholder.
  - **`M1` (LoRA-SFT):** `40.3%` greedy / `73.7%` `pass@8` (ID); `4.3%` greedy / `21.0%` `pass@8` (OOD).
  - **`M2_stable` (Base → GRPO, no SFT):** `0.0%` ID & OOD — reward-hacked `+0.1` format (`2,397/2,400` 12-token echoes).
  - **`M3` (`lr=5e-5` instability ablation):** `32.0%` ID / `0.7%` OOD — KL drift (`0.0218 → 0.1583`) caused `1,426` ID `syntax_error`s.
  - **`M3_stable` (Vanilla GRPO, `lr=5e-6`):** **`52.3%` ID greedy** (`p = 0.0041` vs `M1`), **`7.0%` OOD greedy** (`p = 0.216 ns`), ID **`pass@1 → pass@8` crossover**.
  - **`M4_stable` (Dr. GRPO, `lr=5e-6`):** `51.0%` ID (`p = 0.0110` vs `M1`) / `6.7%` OOD — shorter wrong answers & **`−22.8%` OOD rule violations** (`940` vs `1,217`).
  - **`M5_stable` (Spurious coin-flip control):** `40.3%` ID greedy (`p = 1.000 ns` vs `M1`), `2.9%` OOD sampled (`< M1`) — proves real verifier drove ID RLVR gains.
- **Paper, Weights & Artifacts:** See [`docs/RESEARCH_PAPER.md`](docs/RESEARCH_PAPER.md), [`docs/paper.tex`](docs/paper.tex), [`docs/paper.pdf`](docs/paper.pdf), [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md), [`results/README.md`](results/README.md), and LoRA weights on [Hugging Face Hub (`zoro1005/rlvr-micro-qwen2.5-1.5b`)](https://huggingface.co/zoro1005/rlvr-micro-qwen2.5-1.5b).