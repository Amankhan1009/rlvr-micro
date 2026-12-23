"""Standardized GPU evaluation script for all Countdown models (M0-M5).

Supports:
  - Raw base model evaluation (M0)
  - Base model + LoRA adapter evaluation (M1-M5)
  - Greedy pass@1 + sampled pass@k (via unbiased estimator)
  - Exact AST grading, length splits (correct vs wrong), and error breakdowns
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.config import load_config
from src.eval.metrics import summarize_predictions
from src.verifier.countdown import verify_countdown


def build_prompt(system_prompt: str, user_prompt: str) -> str:
    """Single consistent prompt format reused across SFT, GRPO, and eval."""
    return (
        f"System: {system_prompt.strip()}\n\n"
        f"User: {user_prompt.strip()}\n\n"
        f"Assistant:\n"
    )


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def pick_torch_dtype(torch_mod: Any) -> Any:
    if torch_mod.cuda.is_available():
        major, _minor = torch_mod.cuda.get_device_capability(0)
        # Native fast bf16 requires Ampere+ (compute capability >= 8.0).
        # Tesla T4 is 7.5 (Turing), where float16 is much faster.
        if major >= 8:
            return torch_mod.bfloat16
        return torch_mod.float16
    return torch_mod.float32


def grade_completion(
    text: str,
    num_tokens: int,
    max_new_tokens: int,
    allowed_numbers: list[int],
    target: int,
    reward_cfg: dict[str, Any],
) -> dict[str, Any]:
    res = verify_countdown(
        completion=text,
        allowed_numbers=allowed_numbers,
        target=target,
        format_reward_val=float(reward_cfg["format_reward"]),
        correct_reward_val=float(reward_cfg["correct_reward"]),
        wrong_reward_val=float(reward_cfg["wrong_reward"]),
    )
    return {
        "text": text,
        "num_tokens": int(num_tokens),
        "truncated": int(num_tokens) >= int(max_new_tokens),
        **res.to_dict(),
    }


def generate_batch(
    model: Any,
    tokenizer: Any,
    torch_mod: Any,
    prompts: list[str],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    num_return_sequences: int = 1,
) -> list[tuple[str, int]]:
    """Generate completions for a batch of prompts and return (text, token_len)."""
    device = next(model.parameters()).device
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(device)
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_return_sequences": num_return_sequences,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch_mod.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    results: list[tuple[str, int]] = []
    for seq in output_ids:
        gen_tokens = seq[input_len:]
        # Trim trailing pad tokens from token-count calculation
        non_pad = (gen_tokens != tokenizer.pad_token_id).sum().item()
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        results.append((text, int(non_pad)))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Countdown models (M0-M5).")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--run-name", type=str, required=True, help="e.g. m0_base")
    parser.add_argument("--split", type=str, required=True, choices=["val", "test_id", "test_ood"])
    parser.add_argument("--adapter-path", type=str, default=None, help="Optional LoRA adapter dir")
    parser.add_argument("--init-adapter", type=str, default=None, help="Optional SFT adapter merged before --adapter-path (M3-M5)")
    parser.add_argument("--model-name", type=str, default=None, help="Override base model name")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument("--greedy-batch-size", type=int, default=8)
    parser.add_argument("--n-samples", type=int, default=None, help="Override n_samples_per_problem")
    parser.add_argument("--sample-chunk-size", type=int, default=8, help="Samples per prompt per generate() call")
    parser.add_argument("--sample-prompt-batch-size", type=int, default=8, help="Prompts batched together during sampling")
    parser.add_argument("--skip-samples", action="store_true", help="Only run greedy pass@1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    model_name = args.model_name or cfg["experiment"]["model_name"]
    eval_cfg = cfg["eval"]
    reward_cfg = cfg["reward"]
    seed = int(cfg["experiment"]["seed"])

    max_new_tokens = int(eval_cfg["max_new_tokens"])
    n_samples = int(args.n_samples if args.n_samples is not None else eval_cfg["n_samples_per_problem"])
    sample_temp = float(eval_cfg["sample_temperature"])
    sample_top_p = float(eval_cfg["sample_top_p"])
    pass_k_values = [int(k) for k in eval_cfg["pass_k_values"]]

    split_path = Path(cfg["dataset"]["output_dir"]) / f"{args.split}.jsonl"
    rows = load_jsonl(split_path, limit=args.limit)
    if not rows:
        raise RuntimeError(f"No rows loaded from {split_path}")

    # Lazy imports so py_compile / CLI --help work locally without GPU libs
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dtype = pick_torch_dtype(torch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{args.run_name} | {args.split}] Loading {model_name} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if args.init_adapter:
        from peft import PeftModel

        print(f"Merging init adapter into base: {args.init_adapter}")
        model = PeftModel.from_pretrained(model, args.init_adapter).merge_and_unload()
    if args.adapter_path:
        from peft import PeftModel

        print(f"Attaching LoRA adapter: {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    t0 = time.time()
    prompts = [build_prompt(r["system_prompt"], r["user_prompt"]) for r in rows]

    # 1) Greedy pass@1 (deterministic)
    greedy_outputs: list[tuple[str, int]] = []
    for start in tqdm(range(0, len(prompts), args.greedy_batch_size), desc="Greedy eval"):
        batch_prompts = prompts[start : start + args.greedy_batch_size]
        greedy_outputs.extend(
            generate_batch(
                model=model,
                tokenizer=tokenizer,
                torch_mod=torch,
                prompts=batch_prompts,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
                num_return_sequences=1,
            )
        )

    # 2) Sampled pass@k (batched across prompts for high T4 throughput)
    all_samples_graded: list[list[dict[str, Any]]] = [[] for _ in rows]
    if not args.skip_samples and n_samples > 0:
        batch_starts = list(range(0, len(rows), args.sample_prompt_batch_size))
        for start in tqdm(batch_starts, desc="Sampled eval (batched)"):
            end = min(start + args.sample_prompt_batch_size, len(rows))
            batch_prompts = prompts[start:end]
            batch_rows = rows[start:end]

            remaining = n_samples
            while remaining > 0:
                chunk = min(remaining, args.sample_chunk_size)
                outs = generate_batch(
                    model=model,
                    tokenizer=tokenizer,
                    torch_mod=torch,
                    prompts=batch_prompts,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=sample_temp,
                    top_p=sample_top_p,
                    num_return_sequences=chunk,
                )
                # Hugging Face returns `chunk` contiguous sequences per prompt
                for local_i, row in enumerate(batch_rows):
                    slice_start = local_i * chunk
                    slice_end = slice_start + chunk
                    for s_text, s_toks in outs[slice_start:slice_end]:
                        all_samples_graded[start + local_i].append(
                            grade_completion(
                                text=s_text,
                                num_tokens=s_toks,
                                max_new_tokens=max_new_tokens,
                                allowed_numbers=row["numbers"],
                                target=row["target"],
                                reward_cfg=reward_cfg,
                            )
                        )
                remaining -= chunk

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        g_text, g_toks = greedy_outputs[idx]
        greedy_graded = grade_completion(
            text=g_text,
            num_tokens=g_toks,
            max_new_tokens=max_new_tokens,
            allowed_numbers=row["numbers"],
            target=row["target"],
            reward_cfg=reward_cfg,
        )
        records.append(
            {
                "id": row["id"],
                "split": row["split"],
                "num_count": row["num_count"],
                "numbers": row["numbers"],
                "target": row["target"],
                "greedy": greedy_graded,
                "samples": all_samples_graded[idx],
            }
        )

    elapsed_sec = round(time.time() - t0, 2)
    summary = summarize_predictions(records, pass_k_values=pass_k_values)
    summary["run_name"] = args.run_name
    summary["split"] = args.split
    summary["model_name"] = model_name
    summary["adapter_path"] = args.adapter_path
    summary["seed"] = seed
    summary["max_new_tokens"] = max_new_tokens
    summary["elapsed_seconds"] = elapsed_sec

    metrics_path = Path("results/metrics") / f"{args.run_name}_{args.split}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    preds_path = Path("outputs/eval") / f"{args.run_name}_{args.split}_preds.jsonl"
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    with preds_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n=== Summary: {args.run_name} on {args.split} ({elapsed_sec}s) ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary     : {metrics_path}")
    print(f"Saved raw outputs : {preds_path}")


if __name__ == "__main__":
    main()