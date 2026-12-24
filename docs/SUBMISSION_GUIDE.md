# Research Paper & Submission Guide

An honest, realistic roadmap for releasing and submitting **`rlvr-micro`**.

## 1. Understanding Publication Tiers (Be Realistic)
- **Technical Report (GitHub + HF):** Open reproducible artifact; great portfolio centerpiece, no peer review.
- **arXiv Preprint (`cs.LG` / `cs.CL`):** Timestamped, citable public preprint with permanent DOI/URL. Moderated (not peer-reviewed).
- **Workshop Paper (NeurIPS / ICML / ICLR / ACL / EMNLP workshops):** **Best realistic peer-reviewed target** for a clean, single-seed, single-model empirical study with strong negative controls and failure-mode analysis!
- **Main-Track Peer-Reviewed Paper:** Usually expects multiple model families (e.g., Qwen + Llama + OLMo), 3+ seeds, and multiple benchmarks (e.g., Countdown + Knights & Knaves + GSM8K).

## 2. How to Compile the LaTeX Draft (Zero Local Install Needed)
1. Go to https://www.overleaf.com → **New Project → Blank Project**.
2. Upload:
   - `docs/paper.tex` (rename or set as main file)
   - `docs/references.bib`
   - `results/figures/fig1_greedy_accuracy_ci.pdf`
   - `results/figures/fig2_pass_at_k_curves.pdf`
   - `results/figures/fig3_grpo_training_dynamics.pdf`
   - `results/figures/fig4_error_modes_sampled.pdf`
   *(Update `\includegraphics` paths from `../results/figures/` to just `fig1_...pdf` if all files sit in Overleaf's root folder.)*
3. Click **Recompile** → verify zero errors and clean PDF layout.

## 3. How to Submit to arXiv
1. Create an account at https://arxiv.org/ (first-time submitters in `cs.LG` or `cs.CL` may need an **endorsement** from an existing arXiv author in that category).
2. Download the **source `.zip`** from Overleaf (`Menu → Source`), ensuring `paper.tex`, `references.bib` (or compiled `.bbl`), and all 4 `.pdf` figures are included.
3. Choose primary category **`cs.LG`** (Machine Learning), cross-list **`cs.CL`** (Computation and Language).
4. Upload source, inspect the arXiv-compiled PDF, and submit.

## 4. Suitable Workshop Venues (Check Current CFPs)
- **NeurIPS / ICML / ICLR Workshops** on *Efficient Systems / Small Models*, *RL for LLMs / Post-Training*, or *Mathematical Reasoning / Verification*.
- **ACL / EMNLP Findings or Workshops** on *Trustworthy / Evaluation of Reasoning LLMs* or *Negative Results* tracks (our `M2_stable` reward-hacking, `M3` instability, and `M5_stable` null-control fit negative-results & rigorous-eval workshops strongly!).

## 5. Pre-Submission Checklist
- [x] Zero fabricated citations (`docs/references.bib` verified against arXiv IDs).
- [x] Zero fabricated metrics (every number matches `results/metrics/` JSONs & `statistical_summary.json`).
- [x] Honest reporting of non-significant results (`test_ood` `p = 0.216 ns`).
- [x] Explicit limitations documented (`docs/LIMITATIONS.md`).
- [x] Reproducible public GitHub repository with pinned configs & unit tests.
- [ ] Optional upgrade before workshop submission: add 2nd seed + `Llama-3.2-1B` cross-family check.
