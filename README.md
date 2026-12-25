<div align="center">

# Where Do Tiny-Model RLVR Gains Really Come From?

**An Empirical Study of GRPO, Dr. GRPO, SFT Warmup, and Spurious Rewards on `Qwen2.5-1.5B`**

[![Preprint PDF DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25612651.svg)](https://doi.org/10.5281/zenodo.25612651)
[![Code & Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25612204.svg)](https://doi.org/10.5281/zenodo.25612204)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-LoRA%20Adapters-yellow?logo=huggingface)](https://huggingface.co/zoro1005/rlvr-micro-qwen2.5-1.5b)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

[Paper (PDF)](docs/paper.pdf) · [Preprint (Zenodo)](https://doi.org/10.5281/zenodo.25612651) · [LoRA Weights](https://huggingface.co/zoro1005/rlvr-micro-qwen2.5-1.5b) · [Results](results/README.md) · [Documentation](docs/README.md) · [Future Work](docs/FUTURE_WORK.md)

</div>

---

## Abstract

Reinforcement Learning with Verifiable Rewards (RLVR) via Group Relative Policy Optimization (GRPO) has become standard for reasoning post-training, yet recent studies on 7B–32B models warn of (1) `pass@1` sharpening at the expense of large-$k$ `pass@k`, (2) length-normalization bias inflating wrong outputs, and (3) spurious-reward gains from clipping bias. **`rlvr-micro`** evaluates all three phenomena jointly on **`Qwen/Qwen2.5-1.5B`** (LoRA, `r=16`, `α=32`, `1.182%` trainable parameters) using a zero-leakage synthetic **Countdown** benchmark (**4,300** canonical-unique puzzles; ID: 3–4 numbers → OOD: 5 numbers) and a deterministic **AST + `Fraction`** verifier.

### Key Findings

- **SFT warmup and conservative step sizes are mandatory.** Pure RL (`M2_stable`: `Base → GRPO`) reward-hacks the `+0.1` format bonus with a 12-token placeholder echo (`0.0%` accuracy). Aggressive RL (`M3`: `lr=5e-5`) suffers `42×` KL drift and `1,426` ID `syntax_error`s (`32.0%` ID / `0.7%` OOD).
- **Gentle vanilla GRPO sharpens `pass@1` — with a real `pass@8` crossover.** `M3_stable` (`lr=5e-6`, `β=0.05`) lifts ID greedy `pass@1` from `40.3% → 52.3%` (`+12.0 pp`, `p = 0.0041`) while crossing below `M1` at `pass@8` (`71.0%` vs. `73.7%`). On OOD (5 numbers), it leads at every $k$ (`7.0%` vs. `4.3%` greedy, `p = 0.216` ns at `n = 300`).
- **Dr. GRPO matches accuracy with cleaner outputs.** `M4_stable` reaches `51.0%` ID (`p = 0.0110`) and `6.7%` OOD with shorter wrong answers (`95.5` vs. `99.5` ID tokens; `129.1` vs. `133.7` OOD tokens) and **`22.8%` fewer OOD rule violations** (`940` vs. `1,217`).
- **Genuine verification drives the gains.** A random coin-flip reward control (`M5_stable`) yields `+0.0 pp` ID greedy over SFT (`40.3%`, `p = 1.000`), ruling out clipping-bias amplification when clipping is near zero.

---

## Main Results

Evaluation on `n = 300` problems per split (`sampled n = 8`, `T = 0.8`, `seed = 42`). Brackets denote exact Wilson 95% confidence intervals.

| Model | Method | ID Greedy `pass@1` | ID `pass@8` | ID Tok (Wrong) | OOD Greedy `pass@1` | OOD `pass@8` | OOD Tok (Wrong) |
|---|---|---:|---:|---:|---:|---:|---:|
| `M0` | Base (`Qwen2.5-1.5B`) | `0.0%` `[0.0, 1.3]` | `8.0%` | `12.0` | `0.0%` `[0.0, 1.3]` | `0.7%` | `12.0` |
| `M1` | LoRA-SFT (warmup) | `40.3%` `[34.9, 46.0]` | **`73.7%`** | `97.7` | `4.3%` `[2.5, 7.3]` | `21.0%` | `130.1` |
| `M2_stable` | `Base → GRPO` (`lr=5e-6`) | `0.0%` `[0.0, 1.3]` | `0.0%` | `12.0` | `0.0%` `[0.0, 1.3]` | `0.0%` | `12.0` |
| `M3` | `SFT → GRPO` (`lr=5e-5`) | `32.0%` `[27.0, 37.5]` | `28.3%` | `129.9` | `0.7%` `[0.2, 2.4]` | `0.3%` | `178.7` |
| `M3_stable` | `SFT → GRPO` (`lr=5e-6`) | **`52.3%`** `[46.7, 57.9]` | `71.0%` | `99.5` | **`7.0%`** `[4.6, 10.5]` | **`22.7%`** | `133.7` |
| `M4_stable` | `SFT → Dr. GRPO` (`lr=5e-6`) | `51.0%` `[45.4, 56.6]` | `72.0%` | **`95.5`** | `6.7%` `[4.4, 10.1]` | `19.7%` | **`129.1`** |
| `M5_stable` | `SFT → Spurious` (`lr=5e-6`) | `40.3%` `[34.9, 46.0]` | `72.7%` | `94.4` | `5.0%` `[3.1, 8.1]` | `18.0%` | `122.7` |

**Statistical tests (two-sided Fisher's exact, unpaired):** ID greedy `M3_stable` vs. `M1` (`p = 0.0041`), `M3_stable` vs. `M5_stable` (`p = 0.0041`), `M4_stable` vs. `M1` (`p = 0.0110`), `M5_stable` vs. `M1` (`p = 1.000`). OOD greedy `M3_stable` vs. `M1` (`+2.67 pp`, `p = 0.216` ns). See [`results/README.md`](results/README.md) and [`docs/RESULTS.md`](docs/RESULTS.md) for full breakdowns.

---

## Figures

| Greedy Accuracy (Wilson 95% CIs) | Unbiased `pass@k` Boundary Curves |
|---|---|
| ![Greedy pass@1 with Wilson 95% CIs](results/figures/fig1_greedy_accuracy_ci.png) | ![Unbiased pass@k curves](results/figures/fig2_pass_at_k_curves.png) |

| GRPO Training Dynamics (20-Step Window) | Sampled Error-Mode Breakdown |
|---|---|
| ![GRPO training dynamics](results/figures/fig3_grpo_training_dynamics.png) | ![Sampled error modes](results/figures/fig4_error_modes_sampled.png) |

---

## Quickstart: Load Published LoRA Adapters

Trained adapters (`m1_sft/`, `m3_sft_grpo_stable/`, `m4_sft_dr_grpo_stable/`) are hosted on Hugging Face Hub at [`zoro1005/rlvr-micro-qwen2.5-1.5b`](https://huggingface.co/zoro1005/rlvr-micro-qwen2.5-1.5b). Because `M3_stable` and `M4_stable` were trained **on top of merged `m1_sft`**, always merge `m1_sft` first:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen2.5-1.5B"
repo_id = "zoro1005/rlvr-micro-qwen2.5-1.5b"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto")

# 1) Merge SFT warmup adapter
model = PeftModel.from_pretrained(base, repo_id, subfolder="m1_sft").merge_and_unload()

# 2) Attach RLVR adapter (or swap for "m4_sft_dr_grpo_stable")
model = PeftModel.from_pretrained(model, repo_id, subfolder="m3_sft_grpo_stable")
model.eval()
```

See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for intended use, hyperparameters, and model caveats.

---

## Reproduction

### 1. Local CPU Verification (Dataset, Verifier & Analysis)

```bash
git clone https://github.com/Amankhan1009/rlvr-micro.git
cd rlvr-micro
python3 -m venv .venv && source .venv/bin/activate
pip install --only-binary=:all: -r requirements-local.txt

python -m src.data.generate_countdown   # Generates 4,300 canonical-unique puzzles
python -m pytest -v tests/test_verifier.py  # 12/12 AST + reward-hacking tests
python -m src.data.audit_dataset        # Zero-leakage + gold-answer audit
python -m src.analysis.analyze_results  # Rebuilds summary_table.csv & fig1–fig4
```

### 2. Cloud GPU Training & Evaluation

All `M0`–`M5_stable` experiments are packaged as reproducible Colab/Kaggle notebooks under [`notebooks/`](notebooks/), using `src/train/sft.py`, `src/train/grpo.py`, and `src/eval/evaluate.py` with the single source-of-truth config [`configs/base.yaml`](configs/base.yaml).

---

## Repository Structure

```text
├── configs/base.yaml              # Unified experiment config (M0–M5)
├── data/                          # Generated Countdown splits (zero-leakage)
├── src/
│   ├── data/                      # Generator + canonical overlap auditor
│   ├── verifier/countdown.py      # Deterministic AST + Fraction verifier & M5 control
│   ├── train/                     # LoRA-SFT & GRPO / Dr. GRPO trainers
│   ├── eval/                      # Batched GPU evaluator & unbiased pass@k
│   └── analysis/                  # Statistical tests & figure generation
├── tests/test_verifier.py         # 12 unit & reward-hacking tests
├── notebooks/                     # Reproducible Colab/Kaggle notebooks (01–06)
├── results/
│   ├── metrics/                   # Per-model JSON summaries, audit & stats CSV/JSON
│   └── figures/                   # Publication figures (PNG + vector PDF)
├── docs/                          # Paper (LaTeX/PDF), model card, limitations & roadmap
└── CITATION.cff                   # Machine-readable citation metadata
```

---

## Limitations & Future Work

This study uses a **single random seed (`42`)**, a **single model family (`Qwen2.5-1.5B`)**, a **single synthetic task (`Countdown`)**, conservative unpaired tests, and a near-zero clipping regime. See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for full caveats and [`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md) for the planned **v2** roadmap (multi-seed replication, `Llama-3.2-1B` cross-family validation, and paired McNemar tests toward peer-reviewed workshop submission).

---

## Citation

If you find this study, code, or adapters useful, please cite:

```bibtex
@misc{alam2026rlvrmicro,
  author       = {Alam, Md Aman},
  title        = {Where Do Tiny-Model RLVR Gains Really Come From? An Empirical Study of GRPO, Dr. GRPO, SFT Warmup, and Spurious Rewards on Qwen2.5-1.5B},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25612651},
  url          = {https://doi.org/10.5281/zenodo.25612651},
  note         = {Open-access preprint. Code & data archive: https://doi.org/10.5281/zenodo.25612204}
}
```

## License

Model adapters and code are released under the **Apache License 2.0**, matching the base model [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B). Preprint artifacts on Zenodo are licensed under **CC BY 4.0**.
