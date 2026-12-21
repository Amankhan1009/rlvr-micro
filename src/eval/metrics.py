"""Pure-Python evaluation metrics for Countdown experiments (M0-M5).

Implements the unbiased pass@k estimator (Chen et al., 2021) alongside
format accuracy, length statistics (overall / correct / wrong), truncation
rate, and verifier error-type breakdowns.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k given `n` total samples and `c` correct ones.

    Formula: 1 - C(n - c, k) / C(n, k).
    Returns 1.0 if there are not enough wrong samples to fill a draw of size k.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if n < k:
        raise ValueError(f"n ({n}) must be >= k ({k})")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def _safe_mean(values: list[float | int]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def summarize_predictions(
    records: list[dict[str, Any]],
    pass_k_values: list[int] | None = None,
) -> dict[str, Any]:
    """Aggregate per-problem evaluation records into a single summary dict.

    Each record is expected to contain:
      - "greedy": {"format_ok": bool, "is_correct": bool, "num_tokens": int,
                   "truncated": bool, "error_type": str, "total_reward": float}
      - "samples": list of dicts with the same keys (optional for greedy-only eval)
    """
    if not records:
        raise ValueError("Cannot summarize empty records list.")

    if pass_k_values is None:
        pass_k_values = [1, 2, 4, 8, 16]

    n_problems = len(records)

    greedy_rows = [r["greedy"] for r in records]
    greedy_correct = [1 if g["is_correct"] else 0 for g in greedy_rows]
    greedy_format = [1 if g["format_ok"] else 0 for g in greedy_rows]
    greedy_trunc = [1 if g.get("truncated", False) else 0 for g in greedy_rows]
    greedy_rewards = [float(g.get("total_reward", 0.0)) for g in greedy_rows]

    greedy_tokens_all = [int(g["num_tokens"]) for g in greedy_rows]
    greedy_tokens_correct = [
        int(g["num_tokens"]) for g in greedy_rows if g["is_correct"]
    ]
    greedy_tokens_wrong = [
        int(g["num_tokens"]) for g in greedy_rows if not g["is_correct"]
    ]
    greedy_errors = Counter(str(g["error_type"]) for g in greedy_rows)

    summary: dict[str, Any] = {
        "n_problems": n_problems,
        "greedy_pass_at_1": round(_safe_mean(greedy_correct), 6),
        "greedy_format_ok_rate": round(_safe_mean(greedy_format), 6),
        "greedy_truncated_rate": round(_safe_mean(greedy_trunc), 6),
        "greedy_mean_reward": round(_safe_mean(greedy_rewards), 6),
        "greedy_mean_tokens_all": round(_safe_mean(greedy_tokens_all), 2),
        "greedy_mean_tokens_correct": round(_safe_mean(greedy_tokens_correct), 2),
        "greedy_mean_tokens_wrong": round(_safe_mean(greedy_tokens_wrong), 2),
        "greedy_error_breakdown": dict(sorted(greedy_errors.items())),
    }

    # Compute sampled pass@k if samples exist on records
    sample_lists = [r.get("samples", []) for r in records]
    if all(len(s) > 0 for s in sample_lists):
        min_n = min(len(s) for s in sample_lists)
        pass_at_k: dict[str, float] = {}
        for k in pass_k_values:
            if k <= min_n:
                scores = [
                    estimate_pass_at_k(
                        n=len(s),
                        c=sum(1 for item in s if item["is_correct"]),
                        k=k,
                    )
                    for s in sample_lists
                ]
                pass_at_k[f"pass@{k}"] = round(_safe_mean(scores), 6)

        flat_samples = [item for s in sample_lists for item in s]
        summary["n_samples_per_problem_min"] = min_n
        summary["sampled_pass_at_k"] = pass_at_k
        summary["sampled_format_ok_rate"] = round(
            _safe_mean([1 if x["format_ok"] else 0 for x in flat_samples]), 6
        )
        summary["sampled_mean_tokens_all"] = round(
            _safe_mean([int(x["num_tokens"]) for x in flat_samples]), 2
        )
        summary["sampled_mean_tokens_correct"] = round(
            _safe_mean(
                [int(x["num_tokens"]) for x in flat_samples if x["is_correct"]]
            ),
            2,
        )
        summary["sampled_mean_tokens_wrong"] = round(
            _safe_mean(
                [int(x["num_tokens"]) for x in flat_samples if not x["is_correct"]]
            ),
            2,
        )
        summary["sampled_truncated_rate"] = round(
            _safe_mean([1 if x.get("truncated", False) else 0 for x in flat_samples]),
            6,
        )
        sample_errors = Counter(str(x["error_type"]) for x in flat_samples)
        summary["sampled_error_breakdown"] = dict(sorted(sample_errors.items()))

    return summary


if __name__ == "__main__":
    # Tiny sanity check with fake data
    assert estimate_pass_at_k(4, 0, 1) == 0.0
    assert estimate_pass_at_k(4, 4, 1) == 1.0
    assert abs(estimate_pass_at_k(4, 1, 1) - 0.25) < 1e-9
    assert abs(estimate_pass_at_k(4, 1, 2) - 0.50) < 1e-9
    assert estimate_pass_at_k(4, 2, 3) == 1.0

    demo = [
        {
            "greedy": {
                "format_ok": True,
                "is_correct": True,
                "num_tokens": 50,
                "truncated": False,
                "error_type": "ok",
                "total_reward": 1.1,
            },
            "samples": [
                {
                    "format_ok": True,
                    "is_correct": i < 2,
                    "num_tokens": 60 if i < 2 else 120,
                    "truncated": False,
                    "error_type": "ok" if i < 2 else "wrong_value",
                    "total_reward": 1.1 if i < 2 else 0.1,
                }
                for i in range(4)
            ],
        }
    ]
    print(summarize_predictions(demo, pass_k_values=[1, 2, 4]))
    print("metrics.py sanity check OK")