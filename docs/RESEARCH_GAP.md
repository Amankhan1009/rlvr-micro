# Research Gap

## What Is Already Solved (No False Novelty Claimed)
- GRPO eliminates PPO's critic network (*DeepSeekMath*, 2024).
- Pure RLVR can elicit CoT reasoning on verifiable tasks (*DeepSeek-R1*, *TinyZero*, *Logic-RL*, 2025).
- RL often generalizes better than SFT under rule shifts (*Chu et al.*, 2025).
- Vanilla GRPO suffers from length/optimization bias (*Dr. GRPO*, 2025).
- RLVR often sharpens `pass@1` while narrowing large-`k` `pass@k` (*Yue et al.*, 2025).
- Random/spurious rewards can trigger strong benchmark gains on Qwen2.5 models (*Shao et al.*, 2025).

## Unified Research Gap Tested in `rlvr-micro`
Most critical RLVR studies evaluate `7B–32B` models on large GPU clusters. Under a **tiny-model (`1.5B`), LoRA, free-T4 compute budget**, we combine three tightly linked gaps into one controlled experiment:

1. **Gap A — Spurious-Reward & Reasoning-Boundary Audit at `1.5B`:**
   How much of GRPO's gain on `Qwen2.5-1.5B` comes from true verifiable correctness rewards versus a deterministic **random-reward control (`M5`)**, and does RLVR narrow `pass@8` relative to `M0`?
2. **Gap B — Vanilla GRPO vs. Dr. GRPO Length Efficiency:**
   Starting from the exact same SFT checkpoint (`M1`), does removing GRPO's length and group-std normalization biases (`M4`) reduce completion length (especially on incorrect answers) and truncation rate while preserving ID/OOD accuracy?
3. **Gap C — SFT-Warmup vs. Pure RL on Tiny Models:**
   At `1.5B` scale with sparse base success (`M0`: `0%` greedy, `1.0%` sampled `pass@1`), how do `LoRA-SFT` (`M1`), `Base → GRPO` (`M2`), and `SFT → GRPO` (`M3`) trade off on ID accuracy, OOD generalization, format compliance, and failure modes?