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