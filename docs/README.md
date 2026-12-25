# Project Documentation Index

All research, design, verification, and results documentation for **`rlvr-micro`**.

## Core Research & Design
- [RESEARCH_BACKGROUND.md](RESEARCH_BACKGROUND.md) — Verified 2024–2025 literature review (GRPO, DeepSeek-R1, Dr. GRPO, pass@k boundary, Spurious Rewards).
- [RESEARCH_GAP.md](RESEARCH_GAP.md) — Solved work vs. the combined Gaps A, B, and C tested at `1.5B` scale.
- [EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md) — Unified research question, hypotheses `H1–H4`, `M0–M5` matrix, and compute split.

## Data, Verifier & Metrics
- [DATASET_CARD.md](DATASET_CARD.md) — Synthetic Countdown task, canonical zero-leakage splits (`4,300` rows), audit summary.
- [METRICS_AND_VERIFIER.md](METRICS_AND_VERIFIER.md) — Safe AST + `Fraction` verifier, `M5` spurious reward, unit tests, and unbiased `pass@k`.

## Tracking, Results & Analysis
- [MILESTONES.md](MILESTONES.md) — Phase-by-phase checklist with verified commit hashes.
- [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) — Engineering log of decisions, bugs caught, and T4 speedups.
- [RESULTS.md](RESULTS.md) — Master evaluation table (`M0` verified; `M1–M5` pending).
- [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) — Qualitative and quantitative failure modes across `M0–M5`.

## Final Release & Paper (Phases 12–13)
- [LIMITATIONS.md](LIMITATIONS.md) — Honest methodological, statistical, and compute limitations.
- [FUTURE_WORK.md](FUTURE_WORK.md) — Roadmap toward `rlvr-micro` v2 (multi-seed, `Llama-3.2-1B`, peer-reviewed workshop submission).
- [PROJECT_GUIDE.md](PROJECT_GUIDE.md) — Plain-English & interview explanation guide (pitches, pipeline, glossary, Q&A).
- [MODEL_CARD.md](MODEL_CARD.md) — Model card for `m3_sft_grpo_stable` and `m4_sft_dr_grpo_stable` LoRA adapters.
- [RESEARCH_PAPER.md](RESEARCH_PAPER.md) — Complete paper draft with verified metrics, statistics, and tables.
- [paper.tex](paper.tex), [paper.pdf](paper.pdf) & [references.bib](references.bib) — Compiled arXiv-ready LaTeX manuscript and verified BibTeX citations.

Related: [../results/README.md](../results/README.md) · [../README.md](../README.md)