"""Generate guaranteed-solvable, zero-leakage Countdown datasets.

Creates five disjoint splits using a fixed seed from configs/base.yaml:
  - train_sft.jsonl : ID problems with step-by-step gold traces (for M1 SFT)
  - train_rl.jsonl  : ID problems for GRPO rollouts (for M2-M5)
  - val.jsonl       : ID validation set
  - test_id.jsonl   : held-out ID test set
  - test_ood.jsonl  : held-out OOD test set (more numbers & larger targets)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.config import load_config


SYSTEM_PROMPT = (
    "You are a careful mathematical reasoning assistant. "
    "Solve the Countdown problem using each given number at most once "
    "and only the basic operations +, -, *, /. "
    "Show your step-by-step reasoning inside <think>...</think> tags, "
    "and put only the final arithmetic expression (no equals sign) inside <answer>...</answer> tags."
)


def format_user_prompt(numbers: list[int], target: int) -> str:
    """Build a consistent user prompt used identically across SFT, RL, and eval."""
    nums_str = ", ".join(str(n) for n in numbers)
    return (
        f"Use the numbers [{nums_str}] to reach the target {target}. "
        "Each number may be used at most once, using only +, -, *, /. "
        "Output your reasoning in <think>...</think> and only the final expression in <answer>...</answer>."
    )


def canonical_key(numbers: list[int], target: int) -> tuple[tuple[int, ...], int]:
    """Order-independent fingerprint so [3,5,12] and [12,5,3] count as the same puzzle."""
    return (tuple(sorted(numbers)), target)


def _combine_pair(
    a_val: int,
    a_expr: str,
    b_val: int,
    b_expr: str,
    rng: random.Random,
) -> tuple[int, str, str] | None:
    """Combine two sub-expressions into a valid positive integer operation."""
    ops = ["+", "-", "*", "/"]
    rng.shuffle(ops)

    for op in ops:
        if op == "+":
            val = a_val + b_val
            expr = f"({a_expr} + {b_expr})"
            step = f"{a_val} + {b_val} = {val}"
            return val, expr, step

        if op == "-":
            if a_val == b_val:
                continue
            if a_val < b_val:
                a_val, b_val = b_val, a_val
                a_expr, b_expr = b_expr, a_expr
            val = a_val - b_val
            if val > 0:
                expr = f"({a_expr} - {b_expr})"
                step = f"{a_val} - {b_val} = {val}"
                return val, expr, step

        if op == "*":
            # Skip trivial * 1 when possible, and cap huge intermediates
            if a_val == 1 or b_val == 1:
                continue
            val = a_val * b_val
            if 0 < val <= 10_000:
                expr = f"({a_expr} * {b_expr})"
                step = f"{a_val} * {b_val} = {val}"
                return val, expr, step

        if op == "/":
            if b_val > 1 and a_val % b_val == 0:
                val = a_val // b_val
                expr = f"({a_expr} / {b_expr})"
                step = f"{a_val} / {b_val} = {val}"
                return val, expr, step
            if a_val > 1 and b_val % a_val == 0:
                val = b_val // a_val
                expr = f"({b_expr} / {a_expr})"
                step = f"{b_val} / {a_val} = {val}"
                return val, expr, step

    return None


def generate_one_puzzle(
    rng: random.Random,
    num_counts: list[int],
    min_number: int,
    max_number: int,
    min_target: int,
    max_target: int,
) -> dict[str, Any] | None:
    """Generate a single solvable Countdown puzzle using bottom-up tree construction."""
    k = rng.choice(num_counts)
    numbers = [rng.randint(min_number, max_number) for _ in range(k)]

    # Active pool stores (current_value, expression_string)
    pool: list[tuple[int, str]] = [(n, str(n)) for n in numbers]
    steps: list[str] = []

    while len(pool) > 1:
        idx_a, idx_b = rng.sample(range(len(pool)), 2)
        # Remove higher index first so lower index stays valid
        hi, lo = max(idx_a, idx_b), min(idx_a, idx_b)
        a_val, a_expr = pool.pop(hi)
        b_val, b_expr = pool.pop(lo)

        combined = _combine_pair(a_val, a_expr, b_val, b_expr, rng)
        if combined is None:
            return None

        new_val, new_expr, step_text = combined
        pool.append((new_val, new_expr))
        steps.append(step_text)

    target, full_expr = pool[0]
    if not (min_target <= target <= max_target):
        return None

    # Strip single pair of outer parentheses for cleaner answer formatting
    clean_expr = full_expr[1:-1] if full_expr.startswith("(") and full_expr.endswith(")") else full_expr
    rng.shuffle(numbers)

    think_text = "\n".join(f"Step {i + 1}: {s}" for i, s in enumerate(steps))
    gold_response = (
        f"<think>\n{think_text}\n"
        f"Checking: {clean_expr} = {target}.\n"
        f"</think>\n"
        f"<answer>{clean_expr}</answer>"
    )

    return {
        "numbers": numbers,
        "target": target,
        "num_count": k,
        "gold_expression": clean_expr,
        "gold_response": gold_response,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": format_user_prompt(numbers, target),
    }


def generate_split(
    rng: random.Random,
    split_name: str,
    target_size: int,
    seen_keys: set[tuple[tuple[int, ...], int]],
    num_counts: list[int],
    min_number: int,
    max_number: int,
    min_target: int,
    max_target: int,
) -> list[dict[str, Any]]:
    """Generate `target_size` unique puzzles disjoint from all previously seen keys."""
    rows: list[dict[str, Any]] = []
    max_attempts = target_size * 200
    attempts = 0

    while len(rows) < target_size:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could not reach {target_size} unique puzzles for {split_name} "
                f"after {max_attempts} attempts (got {len(rows)})."
            )

        puzzle = generate_one_puzzle(
            rng=rng,
            num_counts=num_counts,
            min_number=min_number,
            max_number=max_number,
            min_target=min_target,
            max_target=max_target,
        )
        if puzzle is None:
            continue

        key = canonical_key(puzzle["numbers"], puzzle["target"])
        if key in seen_keys:
            continue

        seen_keys.add(key)
        puzzle["id"] = f"{split_name}_{len(rows):05d}"
        puzzle["split"] = split_name
        rows.append(puzzle)

    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    cfg = load_config()
    seed = cfg["experiment"]["seed"]
    ds = cfg["dataset"]
    out_dir = Path(ds["output_dir"])

    rng = random.Random(seed)
    seen_keys: set[tuple[tuple[int, ...], int]] = set()

    id_kwargs = dict(
        num_counts=ds["id_num_counts"],
        min_number=ds["id_min_number"],
        max_number=ds["id_max_number"],
        min_target=ds["id_min_target"],
        max_target=ds["id_max_target"],
    )
    ood_kwargs = dict(
        num_counts=ds["ood_num_counts"],
        min_number=ds["ood_min_number"],
        max_number=ds["ood_max_number"],
        min_target=ds["ood_min_target"],
        max_target=ds["ood_max_target"],
    )

    split_specs = [
        ("train_sft", ds["n_train_sft"], id_kwargs),
        ("train_rl", ds["n_train_rl"], id_kwargs),
        ("val", ds["n_val"], id_kwargs),
        ("test_id", ds["n_test_id"], id_kwargs),
        ("test_ood", ds["n_test_ood"], ood_kwargs),
    ]

    print(f"Generating Countdown splits with seed={seed}...")
    for split_name, size, kwargs in split_specs:
        rows = generate_split(
            rng=rng,
            split_name=split_name,
            target_size=size,
            seen_keys=seen_keys,
            **kwargs,
        )
        out_path = out_dir / f"{split_name}.jsonl"
        write_jsonl(out_path, rows)
        targets = [r["target"] for r in rows]
        print(
            f"  {split_name:<10} : {len(rows):>4} rows | "
            f"num_counts={sorted({r['num_count'] for r in rows})} | "
            f"target=[{min(targets)}, {max(targets)}] -> {out_path}"
        )

    print(f"Total unique canonical puzzles: {len(seen_keys)}")


if __name__ == "__main__":
    main()