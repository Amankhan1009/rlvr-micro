# Model Card — `rlvr-micro` LoRA Adapters

## Model Details
- **Base Model:** [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B)
- **Published Adapters (Hugging Face Hub):** [`zoro1005/rlvr-micro-qwen2.5-1.5b`](https://huggingface.co/zoro1005/rlvr-micro-qwen2.5-1.5b) (`m1_sft/`, `m3_sft_grpo_stable/`, `m4_sft_dr_grpo_stable/`)
- **Loading Note:** `m3_sft_grpo_stable` and `m4_sft_dr_grpo_stable` were trained on top of merged `m1_sft`; always merge `m1_sft` into `Qwen/Qwen2.5-1.5B` first before attaching either RL adapter.
- **Method:** LoRA (`r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, all 7 attention/MLP projections; `18,464,768` trainable params = `1.1820%` of base)
- **Best Accuracy Checkpoint:** `m3_sft_grpo_stable` (merged `m1_sft` + vanilla GRPO, `lr=5e-6`, `kl_beta=0.05`, `250` steps, `G=6`, `ppo_epochs=2`)
- **Best Efficiency / Rule-Compliance Checkpoint:** `m4_sft_dr_grpo_stable` (merged `m1_sft` + Dr. GRPO, identical hyperparameters)
- **Seed:** `42`
- **Precision:** `torch.float16` (Tesla T4 native)
- **License / Policy:** `apache-2.0` (matches `Qwen/Qwen2.5-1.5B`); research code open-source.

## Intended Use
- **Primary use:** Reproducible ML post-training research on small-model RLVR (GRPO vs. Dr. GRPO vs. LoRA-SFT, `pass@k` boundaries, and reward hacking).
- **Out-of-scope use:** General-purpose chat, safety-critical math, code execution, or production decision-making. These adapters are specialized solely to the synthetic Countdown arithmetic prompt format.

## Training Data
- `train_sft.jsonl`: `1,500` synthetic Countdown puzzles (`k ∈ {3, 4}`, targets `[10, 100]`) with deterministic bottom-up `<think>...</think><answer>...</answer>` traces (`M1`).
- `train_rl.jsonl`: `2,000` disjoint synthetic Countdown puzzles (`k ∈ {3, 4}`, targets `[10, 100]`), graded solely by `src/verifier/countdown.py` (`M2–M5`).
- Zero canonical overlap across all 5 splits verified by `src/data/audit_dataset.py`.

## Evaluation Summary (`n = 300` per split)

| Checkpoint | `test_id` Greedy `pass@1` [95% CI] | `test_id` `pass@8` | `test_ood` Greedy `pass@1` [95% CI] | `test_ood` `pass@8` |
|---|---|---|---|---|
| `m0_base` | `0.0%` [0.0%, 1.3%] | `8.0%` | `0.0%` [0.0%, 1.3%] | `0.7%` |
| `m1_sft` | `40.3%` [34.9%, 46.0%] | **`73.7%`** | `4.3%` [2.5%, 7.3%] | `21.0%` |
| `m3_sft_grpo_stable` | **`52.3%`** [46.7%, 57.9%] | `71.0%` | **`7.0%`** [4.6%, 10.5%] | **`22.7%`** |
| `m4_sft_dr_grpo_stable` | `51.0%` [45.4%, 56.6%] | `72.0%` | `6.7%` [4.4%, 10.1%] | `19.7%` |

## Limitations & Risks
See [`LIMITATIONS.md`](LIMITATIONS.md) for single-seed, single-model-family, single-task, and OOD statistical-power caveats.
