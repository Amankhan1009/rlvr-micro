# Development Log

Chronological log of verified engineering decisions, fixes, and measurements.

## 2026-12-21 — Repo, Environment & Config (`050cb0b`)
- Initialized modular repo (`src/data`, `src/verifier`, `src/eval`, `src/train`, `src/analysis`, `tests`, `configs`, `results`, `docs`, `notebooks`).
- **Issue caught:** Local Mac runs **Python 3.14.6** (`aarch64`). Pinned `scipy==1.14.1` attempted source compilation and failed without `gfortran`.
- **Fix:** Switched `requirements-local.txt` to modern `>=` floors with `--only-binary=:all:` → installed pre-built Apple Silicon wheels (`numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pytest 9.2.0`).
- Created single source-of-truth config `configs/base.yaml` (`seed=42`, `Qwen/Qwen2.5-1.5B`).

## 2026-12-21 — Dataset, Verifier & Audit (`604fd99`, `2a49922`)
- Generated 4,300 canonical-unique Countdown puzzles (`1500/2000/200/300/300`).
- Implemented AST + `Fraction` verifier (`src/verifier/countdown.py`) and deterministic SHA-256 spurious reward (`compute_spurious_reward`).
- All **12/12** unit tests passed (`0.01s`).
- Independent audit verified **0 internal duplicates**, **0 cross-split overlaps** (10 pairs), **ID/OOD `num_count` disjoint**, and **4,300/4,300 gold answers = `1.1`**.

## 2026-12-21 — Evaluation Metrics & Runner (`0e8bdd1`, `bd0b4d3`)
- Built unbiased `pass@k` estimator + length-split metrics (`src/eval/metrics.py`).
- Built unified GPU evaluator (`src/eval/evaluate.py`).

## 2026-12-21 — Colab T4 Smoke-Test Discoveries (`a707348`, `caaf394`)
- **Discovery 1 (Precision speedup — 3.0×):** `torch.cuda.is_bf16_supported()` enabled emulated `bfloat16` on Tesla T4 (`sm_75`), making 5-problem smoke test take `207.97s` (`40.30s/it`). Updated `pick_torch_dtype()` to force native `torch.float16` when `major < 8` → dropped to `68.61s` (`13.24s/it`).
- **Discovery 2 (Prompt batching speedup — ~3.0×):** GPU VRAM was only `3.6 / 15.0 GB` during single-prompt sampling (`~70 min` projected). Added `--sample-prompt-batch-size` batching → full `test_id` (`n=300`, `2,400` samples) finished in **`23.7 min`** (`1421.46s`, `5.0 GB` VRAM); full `test_ood` finished in **`21.8 min`** (`1306.7s`, batch size `16`).
- **Discovery 3 (Placeholder echo bug):** Base model `M0` scored `greedy_format_ok_rate = 1.0` in 12 tokens by literally echoing `<think>...</think>\n<answer>...</answer>`. AST verifier blocked correctness (`disallowed_node: 300/300`).

## 2026-12-21 — Phase 6 Complete (`da09726`)
- Downloaded and committed `m0_base_test_id.json`, `m0_base_test_ood.json`, and `notebooks/01_eval_base_m0.ipynb`.

## 2026-12-22 — Phase 7 Complete: `M1` LoRA-SFT (`5b40f35`, `ad1b9d8`)
- Built plain PyTorch LoRA-SFT trainer (`src/train/sft.py`) with completion-only loss masking (`-100`), cosine LR schedule, `float16` + `GradScaler`.
- Trained `M1` on Colab T4 (`18,464,768` trainable params = `1.1820%`, `2` epochs, `188` steps, `490.91s`): `val_loss` dropped **`0.721591 → 0.0553 (ep1) → 0.049922 (ep2)`**.
- Evaluated on `test_id` (`787.86s`): greedy `pass@1 = 40.33%` (`121/300`), sampled `pass@8 = 73.67%`, format OK `100%` greedy / `99.96%` sampled, truncated `0.0%` greedy.
- Evaluated on `test_ood` (`1236.12s`): greedy `pass@1 = 4.33%` (`13/300`), sampled `pass@8 = 21.00%`, format OK `100%` greedy / `99.96%` sampled — nearly a **10× ID→OOD drop**, matching the *SFT Memorizes* pattern.
- Committed `m1_sft_train_log.json`, `m1_sft_test_id.json`, `m1_sft_test_ood.json`, and `notebooks/02_train_eval_sft_m1.ipynb`. Saved `m1_sft_adapter.zip` locally and uploaded to Kaggle dataset `aman1009/m1-sft-adapter`.

## 2026-12-23 — GRPO Trainer & Kaggle Migration (`db6282d`, `7eaa88d`, `88b07c2`)
- Built unified `src/train/grpo.py` supporting `M2–M5` (`vanilla` vs. `dr_grpo` loss, `verifiable` vs. `spurious` reward, memory-saving `merge_and_unload()` + `disable_adapter()` reference model Trick).
- Added `--init-adapter` flag to `src/eval/evaluate.py` (`7eaa88d`) so `M3–M5` evaluate `Base + M1 + RL`.
- Free Colab hit temporary GPU cooldown → migrated training runs to **free Kaggle GPU T4×2**.
- **Bug caught by 5-step smoke test:** `torch.inference_mode()` produced inference tensors that caused `RuntimeError` during `backward()`. Fixed by switching to `torch.no_grad()` and cloning rollout IDs (`88b07c2`).
- `m3_smoke` (`5/5` steps, `59.49s`, `skipped_zero_var=2/5`) verified finite loss, smooth `kl_div` (`0.0006–0.0076`), healthy `clip_frac` (`0.005–0.012`).

## 2026-12-23 — `M3` (`SFT → Vanilla GRPO`) Complete (`e19faa9`)
- Trained `M3` on Kaggle (`250` steps, `G=6`, `ppo_epochs=2`, `lr=5e-5`, `kl_beta=0.02`, `3619.52s`, `14.48s/it`): **`skipped_zero_var = 145 / 250`** (`105` active updates).
- In-training accuracy rose (`25.7% → 38.0%`) while **`kl_div` jumped 7× (`0.0218 → 0.1583`)**.
- **Honest negative finding on held-out exams:** `test_id` dropped `40.3% → 32.0%` greedy (`pass@8: 73.7% → 28.3%`); `test_ood` dropped `4.3% → 0.7%` greedy (`pass@8: 21.0% → 0.33%`). Sampled `syntax_error` exploded from `2 → 1,426` (ID) and `34 → 1,701` (OOD).
- Committed `m3_sft_grpo_train_log.json`, `m3_sft_grpo_test_id.json`, and `m3_sft_grpo_test_ood.json`. Backed up `m3_sft_grpo_adapter.zip` locally outside Git.

## 2026-12-23 — `M3_stable` (`lr=5e-6`, `kl_beta=0.05`) Breakthrough (`b92bc53`, `99ec98d`)
- Hypothesis: `M3`'s collapse came from excessive step size (`lr=5e-5`) and loose KL leash (`0.02`). Changed **only** `--lr 5e-6` (`10×` smaller) and `--kl-beta 0.05` (`2.5×` tighter), keeping `250` steps, `G=6`, `ppo_epochs=2`, and `seed=42` identical.
- Training on Kaggle T4×2 (single GPU, `2629.66s`): **`skipped_zero_var = 102 / 250`** (`148` active updates).
  - Accuracy climbed cleanly: `27.7%` (steps `1–50`) → `33.5%` (`51–150`) → **`47.0%` (`151–250`)**.
  - `kl_div` stayed **`42×` lower** than crashed `M3` (`0.0038` vs. `0.1583`).
  - `clip_frac` stayed `0.0000` (smooth on-manifold updates) — setting up a sharp test of *Spurious Rewards*' clipping-bias mechanism in `M5_stable`!
- Held-out results:
  - `test_id` (`657.11s`): greedy **`52.33%` (`157/300`, `+12.0 pts` vs `M1`)**, sampled `pass@1 = 46.75%` (`+18.8 pts`), **`pass@8 = 71.0%`** (vs `M1`'s `73.7%` — classic **ID `pass@1 → pass@8` crossover**!), format OK **`100.0%`**, truncated **`0.0%`**, `syntax_error` dropped **`1,426 → 1`**.
  - `test_ood` (`1228.4s`): greedy **`7.00%` (`21/300`, `1.62×` vs `M1`)**, sampled `pass@1 = 6.54%` (`1.65×`), **`pass@8 = 22.67%`** (beats `M1` at **every `k`**, `1..8`!).
- Committed `m3_sft_grpo_stable_*.json` (`b92bc53`) and `notebooks/04_train_eval_grpo_m3_stable.ipynb` (`99ec98d`). Backed up `m3_sft_grpo_stable_adapter.zip` locally outside Git.

## 2026-12-24 — `M4_stable` (`SFT → Dr. GRPO`) & OOM Fix (`8d62503`)
- **Issue caught on Colab T4:** First `M4_stable` attempt hit `CUDA out of memory` at step `115/250` during `model(input_ids=full_ids).logits` (`Qwen2.5`'s `151,936`-token vocab × `G=6` long rollout).
- **Permanent fix (`8d62503`):** Enabled `model.enable_input_require_grads()` and `gradient_checkpointing_enable(use_reentrant=False)` in `src/train/grpo.py` (+ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Zero math change, prevented OOM completely, and ran at **`10.54s/it`**.
- Completed `M4_stable` on Colab T4 (`250` steps, `lr=5e-6`, `kl_beta=0.05`, `loss=dr_grpo`, `2636.02s`, **`skipped_zero_var = 96 / 250`**, `154` active updates).
  - In-training accuracy: `27.0%` (`1–50`) → `33.0%` (`51–150`) → `40.7%` (`151–250`); KL stayed even lower than `M3_stable` (`0.0032` vs. `0.0038`), `clip_frac = 0.0000`.
- Held-out results:
  - `test_id` (`758.78s`): greedy `51.00%` (`153/300`), sampled `pass@1 = 40.63%`, `pass@8 = 72.00%` (`+1.0 pt` vs `M3_stable`), greedy wrong tokens **`95.46`** (vs `99.52` on `M3_stable`).
  - `test_ood` (`1372.17s`): greedy `6.67%` (`20/300`), `100.0%` greedy format OK, `0.0%` greedy truncated, greedy wrong tokens **`129.05`** (vs `133.68` on `M3_stable`), sampled `invalid_numbers_used` dropped **`1,217 → 940` (`−22.8%`)**.
- Saved `m4_sft_dr_grpo_stable_*.json` into `results/metrics/` (`bd44005`, `ede98b8`).

## 2026-12-24 — Phase 8 Complete: Parallel `M5_stable` & `M2_stable` on Kaggle `T4 x2` (`4d7e48c`)
- Ran both final experiments **simultaneously** on Kaggle `GPU T4 x2` (`CUDA_VISIBLE_DEVICES=0` for `M5_stable`, `CUDA_VISIBLE_DEVICES=1` for `M2_stable`, `lr=5e-6`, `kl_beta=0.05`, `250` steps, gradient checkpointing enabled). Both exited with code **`0`**.
- **`M5_stable` (`SFT → Spurious Random Control`, GPU 0, `2745.14s`):**
  - `skipped_zero_var = 20 / 250` (`230` active updates); KL stayed tiny (`0.0005 → 0.0046 → 0.0022`), `clip_frac ≈ 0.0001`.
  - Held-out: `test_id` greedy **`40.33%` (`121/300`, exact tie with `M1`)**, sampled `pass@1 = 27.83%` (vs `M1`'s `27.92%`). `test_ood` greedy `5.00%` (`15/300`), sampled `pass@1 = 2.88%` (below `M1`'s `3.96%`), `pass@8 = 18.00%` (below `M1`'s `21.00%`).
  - **Finding:** With `clip_frac ≈ 0`, random coin-flip rewards produced **zero gain**, confirming our AST verifier — not clipping bias or extra RL steps — drove `M3_stable`/`M4_stable`'s gains (sharply refining *Spurious Rewards*, Shao et al., 2025).
- **`M2_stable` (`Base → Vanilla GRPO`, GPU 1, `766.57s`):**
  - `skipped_zero_var = 233 / 250` (only `17` active updates!).
  - Training collapsed cleanly into **format-reward hacking**: `fmt: 0.823 (tok=63.7) → 0.998 (tok=13.0) → 1.000 (tok=13.0)`, `acc = 0.000` throughout, `kl → 0.0000`.
  - Held-out: **`0.0%` greedy and `0.0%` `pass@8` on BOTH ID and OOD** (`disallowed_node: 2,397/2,400` on both splits — pure 12-token `<think>...</think><answer>...</answer>` echo!).
- Committed all 6 JSONs + `notebooks/06_train_eval_m5_m2_parallel.ipynb` (`4d7e48c`).