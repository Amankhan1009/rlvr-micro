# Project Milestones

- [x] **Phase 1 — Literature Review** (8 verified arXiv papers; 3 combined gaps selected)
- [x] **Phase 2 — Research Design** (Countdown ID→OOD, `Qwen/Qwen2.5-1.5B`, `M0–M5` matrix, `M5` random control)
- [x] **Phase 3 — Environment & Repo Setup** (`050cb0b`: repo layout, `.gitignore`, split requirements, `configs/base.yaml`)
- [x] **Phase 4 — Dataset & Leakage Audit** (`2a49922`: 4,300 unique puzzles, 0 overlaps across 10 pairs, 0 gold failures)
- [x] **Phase 5 — Verifier & Unit Tests** (`604fd99`, `2a49922`: AST + `Fraction` verifier, 12/12 `pytest` passed)
- [x] **Phase 6 — Base Model Evaluation (`M0`)** (`da09726`: `test_id` & `test_ood` `n=300` complete + Colab notebook saved)
- [ ] **Phase 7 — LoRA-SFT Baseline (`M1`)** *(Next)*
- [ ] **Phase 8 — GRPO Training (`M2`, `M3`, `M4`, `M5`)**
- [ ] **Phase 9 — Controlled Ablations & Failure Analysis**
- [ ] **Phase 10 — Statistical Analysis & Figures** (bootstrap 95% CIs, paired McNemar's test, plots)
- [ ] **Phase 11 — Optional Quantization Slice (`FP16 → Q8 → Q4`)**
- [ ] **Phase 12 — Documentation & Reproducible Release**
- [ ] **Phase 13 — Research Paper & Submission Guide**