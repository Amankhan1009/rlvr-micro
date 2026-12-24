"""Clean, self-contained GRPO / Dr. GRPO / Spurious-Control trainer (M2-M5).

Supports all four RL runs with identical architecture and optimizer settings:
  - M2 (m2_base_grpo)    : init=base,   loss=vanilla, reward=verifiable
  - M3 (m3_sft_grpo)     : init=m1_sft, loss=vanilla, reward=verifiable
  - M4 (m4_sft_dr_grpo)  : init=m1_sft, loss=dr_grpo, reward=verifiable
  - M5 (m5_sft_spurious) : init=m1_sft, loss=vanilla, reward=spurious

Memory-saving reference policy trick:
  If --init-adapter is passed (M3-M5), the SFT adapter is merged into the
  frozen base weights once at startup and a fresh LoRA adapter is attached
  on top. Calling `model.disable_adapter()` then yields exact reference
  log-probabilities with zero extra VRAM.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.config import load_config
from src.eval.evaluate import build_prompt, load_jsonl, pick_torch_dtype
from src.verifier.countdown import compute_spurious_reward, verify_countdown


def compute_group_advantages(
    rewards: list[float],
    loss_variant: str,
) -> list[float]:
    """Compute group-relative advantages for one prompt's rollout group.

    - vanilla : (r_i - mean) / (std + 1e-6)
    - dr_grpo : (r_i - mean)  [removes std-normalization bias]
    """
    g = len(rewards)
    if g == 0:
        return []
    mean_r = sum(rewards) / g
    var_r = sum((r - mean_r) ** 2 for r in rewards) / g
    std_r = math.sqrt(var_r)

    if std_r < 1e-8:
        # All completions in the group got identical reward -> zero learning signal
        return [0.0 for _ in rewards]

    if loss_variant == "vanilla":
        return [(r - mean_r) / (std_r + 1e-6) for r in rewards]
    if loss_variant == "dr_grpo":
        return [r - mean_r for r in rewards]
    raise ValueError(f"Unknown loss_variant: {loss_variant}")


def score_completion(
    text: str,
    problem_id: str,
    allowed_numbers: list[int],
    target: int,
    reward_mode: str,
    reward_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Score a single RL rollout using either the real verifier or M5 control."""
    if reward_mode == "verifiable":
        res = verify_countdown(
            completion=text,
            allowed_numbers=allowed_numbers,
            target=target,
            format_reward_val=float(reward_cfg["format_reward"]),
            correct_reward_val=float(reward_cfg["correct_reward"]),
            wrong_reward_val=float(reward_cfg["wrong_reward"]),
        )
    elif reward_mode == "spurious":
        res = compute_spurious_reward(
            completion=text,
            problem_id=problem_id,
            spurious_seed=int(reward_cfg["spurious_seed"]),
            format_reward_val=float(reward_cfg["format_reward"]),
            correct_reward_val=float(reward_cfg["correct_reward"]),
            wrong_reward_val=float(reward_cfg["wrong_reward"]),
        )
    else:
        raise ValueError(f"Unknown reward_mode: {reward_mode}")
    return res.to_dict()


def compute_completion_token_logprobs(
    model: Any,
    full_ids: Any,
    attention_mask: Any,
    prompt_len: int,
    comp_lengths: list[int],
    torch_mod: Any,
    dtype: Any,
    use_amp: bool,
) -> tuple[list[Any], list[Any]]:
    """Return per-sequence 1D tensors of token log-probs over completion tokens."""
    with torch_mod.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
        logits = model(input_ids=full_ids, attention_mask=attention_mask).logits

    # Shift by 1 for next-token prediction: logits[:, t] predicts token[:, t + 1]
    shift_logits = logits[:, prompt_len - 1 : -1, :].float()
    shift_targets = full_ids[:, prompt_len:]
    log_probs_all = torch_mod.nn.functional.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs_all.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)

    per_seq_lp: list[Any] = []
    per_seq_mask: list[Any] = []
    for i, clen in enumerate(comp_lengths):
        if clen <= 0:
            per_seq_lp.append(token_lp[i, :0])
            per_seq_mask.append(token_lp[i, :0])
        else:
            per_seq_lp.append(token_lp[i, :clen])
            per_seq_mask.append(torch_mod.ones(clen, device=token_lp.device, dtype=token_lp.dtype))
    return per_seq_lp, per_seq_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GRPO / Dr. GRPO / Spurious Control (M2-M5).")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--run-name", type=str, required=True, help="e.g. m3_sft_grpo")
    parser.add_argument("--output-dir", type=str, required=True, help="e.g. outputs/m3_sft_grpo")
    parser.add_argument("--init-adapter", type=str, default=None, help="SFT LoRA adapter dir (M3-M5)")
    parser.add_argument("--loss-variant", type=str, required=True, choices=["vanilla", "dr_grpo"])
    parser.add_argument("--reward-mode", type=str, required=True, choices=["verifiable", "spurious"])
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--ppo-epochs", type=int, default=2, help="Gradient passes per rollout batch")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--kl-beta", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(args.seed if args.seed is not None else cfg["experiment"]["seed"])
    model_name = cfg["experiment"]["model_name"]
    data_dir = Path(cfg["dataset"]["output_dir"])
    reward_cfg = cfg["reward"]
    lora_cfg_dict = cfg["lora"]
    grpo_cfg = cfg["grpo"]

    max_steps = int(args.max_steps if args.max_steps is not None else grpo_cfg["max_steps"])
    group_size = int(args.group_size if args.group_size is not None else grpo_cfg["group_size"])
    max_new_tokens = int(
        args.max_new_tokens if args.max_new_tokens is not None else grpo_cfg["max_new_tokens"]
    )
    temperature = float(grpo_cfg["temperature"])
    top_p = float(grpo_cfg["top_p"])
    clip_eps = float(grpo_cfg["clip_epsilon"])
    kl_beta = float(args.kl_beta if args.kl_beta is not None else grpo_cfg["kl_beta"])
    lr = float(args.lr if args.lr is not None else grpo_cfg["learning_rate"])

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_torch_dtype(torch)
    use_amp = device == "cuda"
    use_scaler = device == "cuda" and dtype == torch.float16

    print(
        f"[{args.run_name}] model={model_name} | init={args.init_adapter or 'BASE'} | "
        f"loss={args.loss_variant} | reward={args.reward_mode} | "
        f"steps={max_steps} | G={group_size} | ppo_epochs={args.ppo_epochs} | "
        f"kl_beta={kl_beta} | lr={lr} | dtype={dtype}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    train_rows = load_jsonl(data_dir / "train_rl.jsonl")
    if not train_rows:
        raise RuntimeError("train_rl.jsonl is empty.")
    rng = random.Random(seed)
    rng.shuffle(train_rows)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )

    # Merge SFT adapter once so frozen base weights == exact M1 reference policy
    if args.init_adapter:
        print(f"Merging SFT warmup adapter into base weights: {args.init_adapter}")
        sft_model = PeftModel.from_pretrained(base_model, args.init_adapter)
        base_model = sft_model.merge_and_unload()

    lora_config = LoraConfig(
        r=int(lora_cfg_dict["r"]),
        lora_alpha=int(lora_cfg_dict["lora_alpha"]),
        lora_dropout=float(lora_cfg_dict["lora_dropout"]),
        target_modules=list(lora_cfg_dict["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history: list[dict[str, Any]] = []
    skipped_zero_var = 0
    t0 = time.time()

    pbar = tqdm(range(1, max_steps + 1), desc=f"GRPO {args.run_name}")
    for step in pbar:
        row = train_rows[(step - 1) % len(train_rows)]
        prompt = build_prompt(row["system_prompt"], row["user_prompt"])

        prompt_enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        prompt_len = int(prompt_enc["input_ids"].shape[1])

        # 1) Rollout G completions from current policy
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_ids = model.generate(
                **prompt_enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=group_size,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        comp_ids = gen_ids[:, prompt_len:]
        comp_lengths: list[int] = []
        texts: list[str] = []
        graded: list[dict[str, Any]] = []

        for i in range(group_size):
            seq = comp_ids[i]
            # Include first EOS token if present, exclude trailing pad tokens
            eos_positions = (seq == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) > 0:
                clen = int(eos_positions[0].item()) + 1
            else:
                clen = int(seq.shape[0])
            comp_lengths.append(clen)

            text = tokenizer.decode(seq[:clen], skip_special_tokens=True)
            texts.append(text)
            graded.append(
                score_completion(
                    text=text,
                    problem_id=row["id"],
                    allowed_numbers=row["numbers"],
                    target=row["target"],
                    reward_mode=args.reward_mode,
                    reward_cfg=reward_cfg,
                )
            )

        rewards = [float(g["total_reward"]) for g in graded]
        advantages = compute_group_advantages(rewards, args.loss_variant)
        mean_r = sum(rewards) / group_size
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / group_size)
        format_rate = sum(1.0 for g in graded if g["format_ok"]) / group_size
        correct_rate = sum(1.0 for g in graded if g["is_correct"]) / group_size
        mean_toks = sum(comp_lengths) / group_size
        corr_toks = [comp_lengths[i] for i in range(group_size) if graded[i]["is_correct"]]
        wrong_toks = [comp_lengths[i] for i in range(group_size) if not graded[i]["is_correct"]]

        if all(a == 0.0 for a in advantages):
            skipped_zero_var += 1
            history.append(
                {
                    "step": step,
                    "skipped": True,
                    "mean_reward": round(mean_r, 4),
                    "reward_std": round(std_r, 4),
                    "format_ok_rate": round(format_rate, 4),
                    "correct_rate": round(correct_rate, 4),
                    "mean_tokens": round(mean_toks, 2),
                    "mean_tokens_correct": round(sum(corr_toks) / len(corr_toks), 2) if corr_toks else 0.0,
                    "mean_tokens_wrong": round(sum(wrong_toks) / len(wrong_toks), 2) if wrong_toks else 0.0,
                    "kl_div": 0.0,
                    "clip_frac": 0.0,
                    "loss": 0.0,
                }
            )
            pbar.set_postfix({"r": f"{mean_r:.2f}", "ok": f"{correct_rate:.2f}", "tok": f"{mean_toks:.0f}", "skip": skipped_zero_var})
            continue

        # Build attention mask over prompt + valid completion tokens
        full_ids = gen_ids.clone()
        full_len = int(full_ids.shape[1])
        attn_mask = torch.ones((group_size, full_len), dtype=torch.long, device=device)
        for i, clen in enumerate(comp_lengths):
            if prompt_len + clen < full_len:
                attn_mask[i, prompt_len + clen :] = 0

        # 2) Cache old & reference log-probs (no grad, zero extra VRAM)
        model.config.use_cache = False
        with torch.inference_mode():
            old_lp_list, _ = compute_completion_token_logprobs(
                model, full_ids, attn_mask, prompt_len, comp_lengths, torch, dtype, use_amp
            )
            with model.disable_adapter():
                ref_lp_list, _ = compute_completion_token_logprobs(
                    model, full_ids, attn_mask, prompt_len, comp_lengths, torch, dtype, use_amp
                )

        old_lp_detached = [t.detach() for t in old_lp_list]
        ref_lp_detached = [t.detach() for t in ref_lp_list]

        # 3) Policy gradient update (ppo_epochs passes over cached rollout)
        model.train()
        last_loss = 0.0
        last_kl = 0.0
        last_clip = 0.0

        for _ep in range(args.ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            cur_lp_list, _ = compute_completion_token_logprobs(
                model, full_ids, attn_mask, prompt_len, comp_lengths, torch, dtype, use_amp
            )

            seq_losses = []
            kl_vals = []
            clip_counts = 0
            total_toks = 0

            for i in range(group_size):
                if comp_lengths[i] <= 0:
                    continue
                cur_lp = cur_lp_list[i]
                old_lp = old_lp_detached[i]
                ref_lp = ref_lp_detached[i]
                adv = advantages[i]

                log_ratio = torch.clamp(cur_lp - old_lp, min=-10.0, max=10.0)
                ratio = torch.exp(log_ratio)
                unclipped = ratio * adv
                clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_loss = -torch.minimum(unclipped, clipped)

                # Schulman k3 non-negative KL estimator
                ref_diff = torch.clamp(ref_lp - cur_lp, min=-10.0, max=10.0)
                kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

                tok_loss = pg_loss + kl_beta * kl_tok

                # CORE DIFFERENCE: vanilla divides by |o_i|; dr_grpo divides by constant max_new_tokens
                denom = float(comp_lengths[i]) if args.loss_variant == "vanilla" else float(max_new_tokens)
                seq_losses.append(tok_loss.sum() / denom)

                kl_vals.append(float(kl_tok.mean().item()))
                clip_counts += int(((ratio - 1.0).abs() > clip_eps).sum().item())
                total_toks += comp_lengths[i]

            loss = torch.stack(seq_losses).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            last_loss = float(loss.item())
            last_kl = sum(kl_vals) / len(kl_vals) if kl_vals else 0.0
            last_clip = clip_counts / max(1, total_toks)

        history.append(
            {
                "step": step,
                "skipped": False,
                "mean_reward": round(mean_r, 4),
                "reward_std": round(std_r, 4),
                "format_ok_rate": round(format_rate, 4),
                "correct_rate": round(correct_rate, 4),
                "mean_tokens": round(mean_toks, 2),
                "mean_tokens_correct": round(sum(corr_toks) / len(corr_toks), 2) if corr_toks else 0.0,
                "mean_tokens_wrong": round(sum(wrong_toks) / len(wrong_toks), 2) if wrong_toks else 0.0,
                "kl_div": round(last_kl, 6),
                "clip_frac": round(last_clip, 6),
                "loss": round(last_loss, 6),
            }
        )
        pbar.set_postfix(
            {
                "r": f"{mean_r:.2f}",
                "ok": f"{correct_rate:.2f}",
                "tok": f"{mean_toks:.0f}",
                "kl": f"{last_kl:.3f}",
                "clip": f"{last_clip:.2f}",
            }
        )

    elapsed = round(time.time() - t0, 2)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    log_path = Path("results/metrics") / f"{args.run_name}_train_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": args.run_name,
        "model_name": model_name,
        "init_adapter": args.init_adapter,
        "loss_variant": args.loss_variant,
        "reward_mode": args.reward_mode,
        "seed": seed,
        "max_steps": max_steps,
        "group_size": group_size,
        "ppo_epochs": args.ppo_epochs,
        "max_new_tokens": max_new_tokens,
        "kl_beta": kl_beta,
        "lr": lr,
        "skipped_zero_var_steps": skipped_zero_var,
        "elapsed_seconds": elapsed,
        "output_dir": str(out_dir),
        "history": history,
    }
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved GRPO adapter : {out_dir}")
    print(f"Saved train log    : {log_path} ({elapsed}s, skipped_zero_var={skipped_zero_var}/{max_steps})")


if __name__ == "__main__":
    main()