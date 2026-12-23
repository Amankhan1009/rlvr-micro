# Project Milestones

- [x] **Phase 1 — Literature Review** (8 verified arXiv papers; 3 combined gaps selected)
- [x] **Phase 2 — Research Design** (Countdown ID→OOD, `Qwen/Qwen2.5-1.5B`, `M0–M5` matrix, `M5` random control)
- [x] **Phase 3 — Environment & Repo Setup** (`050cb0b`: repo layout, `.gitignore`, split requirements, `configs/base.yaml`)
- [x] **Phase 4 — Dataset & Leakage Audit** (`2a49922`: 4,300 unique puzzles, 0 overlaps across 10 pairs, 0 gold failures)
- [x] **Phase 5 — Verifier & Unit Tests** (`604fd99`, `2a49922`: AST + `Fraction` verifier, 12/12 `pytest` passed)
- [x] **Phase 6 — Base Model Evaluation (`M0`)** (`da09726`: `test_id` & `test_ood` `n=300` complete + Colab notebook saved)
- [x] **Phase 7 — LoRA-SFT Baseline (`M1`)** (`5b40f35`, `ad1b9d8`: trained 2 epochs in `490.91s`, `val_loss: 0.7216 → 0.0499`, `test_id` greedy `40.3%` / `pass@8` `73.7%`, `test_ood` greedy `4.3%` / `pass@8` `21.0%`, notebook saved)
- [ ] **Phase 8 — GRPO Training (`M2`, `M3`, `M4`, `M5`)** *(In Progress)*
  - [x] Unified trainer (`db6282d`: `src/train/grpo.py`) & `--init-adapter` eval support (`7eaa88d`)
  - [x] **`M3` (`SFT → Vanilla GRPO`, `lr=5e-5`, `kl_beta=0.02`)** (`88b07c2`, `e19faa9`: `250` steps, `3619.52s`, `test_id` greedy `32.0%` / `pass@8` `28.3%`, `test_ood` greedy `0.7%` / `pass@8` `0.33%`)
  - [ ] **`M2` (`Base → GRPO`)**
  - [ ] **`M4` (`SFT → Dr. GRPO`)**
  - [ ] **`M5` (`SFT → Spurious Control`)**
- [ ] **Phase 9 — Controlled Ablations & Failure Analysis**
- [ ] **Phase 10 — Statistical Analysis & Figures** (bootstrap 95% CIs, paired McNemar's test, plots)
- [ ] **Phase 11 — Optional Quantization Slice (`FP16 → Q8 → Q4`)**
- [ ] **Phase 12 — Documentation & Reproducible Release**
- [ ] **Phase 13 — Research Paper & Submission Guide**