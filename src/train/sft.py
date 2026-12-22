"""Clean LoRA-SFT training script for M1 (Countdown imitation baseline).

Uses a plain PyTorch loop (no fragile trainer wrappers) with:
  - Completion-only cross-entropy loss (prompt tokens masked with -100)
  - Native float16 on T4 (bfloat16 on Ampere+) with GradScaler
  - Cosine LR schedule with linear warmup
  - Exact config reuse from configs/base.yaml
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


def tokenize_sft_example(
    tokenizer: Any,
    prompt: str,
    response: str,
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Tokenize prompt + gold response, masking prompt tokens with -100."""
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    resp_ids = tokenizer(response + tokenizer.eos_token, add_special_tokens=False)["input_ids"]

    input_ids = (prompt_ids + resp_ids)[:max_seq_len]
    labels = ([-100] * len(prompt_ids) + resp_ids)[:max_seq_len]
    return input_ids, labels


def collate_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    torch_mod: Any,
    device: str,
) -> dict[str, Any]:
    """Right-pad a batch of (input_ids, labels) pairs for causal LM training."""
    max_len = max(len(x[0]) for x in batch)
    input_ids_batch = []
    attention_mask_batch = []
    labels_batch = []

    for ids, lbls in batch:
        pad_len = max_len - len(ids)
        input_ids_batch.append(ids + [pad_token_id] * pad_len)
        attention_mask_batch.append([1] * len(ids) + [0] * pad_len)
        labels_batch.append(lbls + [-100] * pad_len)

    return {
        "input_ids": torch_mod.tensor(input_ids_batch, dtype=torch_mod.long, device=device),
        "attention_mask": torch_mod.tensor(attention_mask_batch, dtype=torch_mod.long, device=device),
        "labels": torch_mod.tensor(labels_batch, dtype=torch_mod.long, device=device),
    }


def evaluate_loss(
    model: Any,
    examples: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_token_id: int,
    torch_mod: Any,
    device: str,
    dtype: Any,
) -> float:
    """Compute mean validation loss without gradient updates."""
    model.eval()
    losses: list[float] = []
    use_amp = device == "cuda"

    with torch_mod.inference_mode():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            tensors = collate_batch(batch, pad_token_id, torch_mod, device)
            with torch_mod.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                out = model(**tensors)
            losses.append(float(out.loss.item()))

    model.train()
    return sum(losses) / len(losses) if losses else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train M1 LoRA-SFT baseline.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--run-name", type=str, default="m1_sft")
    parser.add_argument("--output-dir", type=str, default="outputs/m1_sft")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(cfg["experiment"]["seed"])
    model_name = cfg["experiment"]["model_name"]
    data_dir = Path(cfg["dataset"]["output_dir"])
    sft_cfg = cfg["sft"]
    lora_cfg_dict = cfg["lora"]

    epochs = int(args.epochs if args.epochs is not None else sft_cfg["epochs"])
    batch_size = int(sft_cfg["batch_size"])
    grad_accum = int(sft_cfg["grad_accum_steps"])
    lr = float(sft_cfg["learning_rate"])
    warmup_ratio = float(sft_cfg["warmup_ratio"])
    max_seq_len = int(sft_cfg["max_seq_len"])

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_torch_dtype(torch)
    use_scaler = device == "cuda" and dtype == torch.float16
    print(f"[{args.run_name}] Model={model_name} | device={device} | dtype={dtype} | epochs={epochs}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_rows = load_jsonl(data_dir / "train_sft.jsonl", limit=args.limit_train)
    val_rows = load_jsonl(data_dir / "val.jsonl", limit=args.limit_val)

    train_examples = [
        tokenize_sft_example(
            tokenizer,
            build_prompt(r["system_prompt"], r["user_prompt"]),
            r["gold_response"],
            max_seq_len=max_seq_len,
        )
        for r in train_rows
    ]
    val_examples = [
        tokenize_sft_example(
            tokenizer,
            build_prompt(r["system_prompt"], r["user_prompt"]),
            r["gold_response"],
            max_seq_len=max_seq_len,
        )
        for r in val_rows
    ]
    print(f"Tokenized {len(train_examples)} train examples, {len(val_examples)} val examples.")

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    base_model.config.use_cache = False

    lora_config = LoraConfig(
        r=int(lora_cfg_dict["r"]),
        lora_alpha=int(lora_cfg_dict["lora_alpha"]),
        lora_dropout=float(lora_cfg_dict["lora_dropout"]),
        target_modules=list(lora_cfg_dict["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_examples) / (batch_size * grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history: list[dict[str, Any]] = []
    global_step = 0
    t0 = time.time()

    init_val_loss = evaluate_loss(
        model, val_examples, batch_size, tokenizer.pad_token_id, torch, device, dtype
    )
    print(f"Step 0 | initial val_loss={init_val_loss:.4f}")
    history.append({"step": 0, "epoch": 0, "val_loss": round(init_val_loss, 6)})

    model.train()
    for epoch in range(1, epochs + 1):
        random.shuffle(train_examples)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_count = 0

        num_batches = math.ceil(len(train_examples) / batch_size)
        pbar = tqdm(range(num_batches), desc=f"SFT Epoch {epoch}/{epochs}")
        for b_idx in pbar:
            start = b_idx * batch_size
            batch = train_examples[start : start + batch_size]
            tensors = collate_batch(batch, tokenizer.pad_token_id, torch, device)

            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                out = model(**tensors)
                loss = out.loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(out.loss.item())
            micro_count += 1

            is_update_step = ((b_idx + 1) % grad_accum == 0) or (b_idx + 1 == num_batches)
            if is_update_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                avg_loss = running_loss / max(1, micro_count)
                cur_lr = float(scheduler.get_last_lr()[0])
                pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{cur_lr:.2e}"})

                if global_step % 10 == 0 or global_step == total_steps:
                    history.append(
                        {
                            "step": global_step,
                            "epoch": epoch,
                            "train_loss": round(avg_loss, 6),
                            "lr": cur_lr,
                        }
                    )
                running_loss = 0.0
                micro_count = 0

        val_loss = evaluate_loss(
            model, val_examples, batch_size, tokenizer.pad_token_id, torch, device, dtype
        )
        print(f"End Epoch {epoch} | step={global_step} | val_loss={val_loss:.4f}")
        history.append(
            {"step": global_step, "epoch": epoch, "val_loss": round(val_loss, 6)}
        )

    elapsed = round(time.time() - t0, 2)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    log_path = Path("results/metrics") / f"{args.run_name}_train_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_payload = {
        "run_name": args.run_name,
        "model_name": model_name,
        "seed": seed,
        "epochs": epochs,
        "n_train": len(train_examples),
        "n_val": len(val_examples),
        "total_steps": global_step,
        "elapsed_seconds": elapsed,
        "output_dir": str(out_dir),
        "initial_val_loss": round(init_val_loss, 6),
        "final_val_loss": round(history[-1]["val_loss"], 6),
        "history": history,
    }
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(log_payload, f, indent=2)

    print(f"\nSaved LoRA adapter : {out_dir}")
    print(f"Saved train log    : {log_path} ({elapsed}s)")


if __name__ == "__main__":
    main()