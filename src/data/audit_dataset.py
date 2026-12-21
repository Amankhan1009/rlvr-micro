"""Independent leakage and gold-answer validity audit for Countdown splits."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import load_config
from src.data.generate_countdown import canonical_key
from src.verifier.countdown import verify_countdown


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    cfg = load_config()
    ds = cfg["dataset"]
    data_dir = Path(ds["output_dir"])

    expected_sizes = {
        "train_sft": ds["n_train_sft"],
        "train_rl": ds["n_train_rl"],
        "val": ds["n_val"],
        "test_id": ds["n_test_id"],
        "test_ood": ds["n_test_ood"],
    }

    splits: dict[str, list[dict[str, Any]]] = {}
    split_keys: dict[str, set[tuple[tuple[int, ...], int]]] = {}
    split_stats: dict[str, Any] = {}

    total_gold_failures = 0
    total_internal_dupes = 0

    print("=== Countdown Dataset & Leakage Audit ===")
    for name, exp_size in expected_sizes.items():
        path = data_dir / f"{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")

        rows = load_jsonl(path)
        splits[name] = rows

        keys = [canonical_key(r["numbers"], r["target"]) for r in rows]
        unique_keys = set(keys)
        internal_dupes = len(keys) - len(unique_keys)
        total_internal_dupes += internal_dupes
        split_keys[name] = unique_keys

        gold_ok = 0
        error_counts: Counter[str] = Counter()
        for r in rows:
            res = verify_countdown(
                completion=r["gold_response"],
                allowed_numbers=r["numbers"],
                target=r["target"],
            )
            if res.is_correct and res.format_ok and res.total_reward == 1.1:
                gold_ok += 1
            else:
                error_counts[res.error_type] += 1

        gold_failures = len(rows) - gold_ok
        total_gold_failures += gold_failures
        targets = [r["target"] for r in rows]
        num_counts = sorted({r["num_count"] for r in rows})

        split_stats[name] = {
            "n_rows": len(rows),
            "expected_rows": exp_size,
            "size_ok": len(rows) == exp_size,
            "internal_duplicates": internal_dupes,
            "num_counts": num_counts,
            "target_min": min(targets),
            "target_max": max(targets),
            "gold_verified_ok": gold_ok,
            "gold_failures": gold_failures,
            "gold_error_breakdown": dict(error_counts),
        }

        print(
            f"  {name:<10}: rows={len(rows):>4}/{exp_size:<4} | "
            f"dupes={internal_dupes} | gold_ok={gold_ok}/{len(rows)} | "
            f"k={num_counts} | target=[{min(targets)}, {max(targets)}]"
        )

    # Check every pair of splits for canonical-key overlap
    pair_overlaps: dict[str, int] = {}
    total_cross_overlap = 0
    for a, b in itertools.combinations(expected_sizes.keys(), 2):
        overlap = len(split_keys[a] & split_keys[b])
        pair_overlaps[f"{a}__vs__{b}"] = overlap
        total_cross_overlap += overlap

    # Check strict ID vs OOD num_count separation
    id_k = set(ds["id_num_counts"])
    ood_k = set(ds["ood_num_counts"])
    id_ood_k_disjoint = len(id_k & ood_k) == 0

    all_passed = (
        all(s["size_ok"] for s in split_stats.values())
        and total_internal_dupes == 0
        and total_cross_overlap == 0
        and total_gold_failures == 0
        and id_ood_k_disjoint
    )

    report = {
        "seed": cfg["experiment"]["seed"],
        "all_checks_passed": all_passed,
        "total_internal_duplicates": total_internal_dupes,
        "total_cross_split_overlaps": total_cross_overlap,
        "total_gold_failures": total_gold_failures,
        "id_ood_num_count_disjoint": id_ood_k_disjoint,
        "pair_overlaps": pair_overlaps,
        "splits": split_stats,
    }

    out_path = Path("results/metrics/dataset_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nCross-split overlaps : {total_cross_overlap} (across {len(pair_overlaps)} pairs)")
    print(f"ID/OOD k disjoint    : {id_ood_k_disjoint}")
    print(f"Gold failures        : {total_gold_failures}")
    print(f"ALL CHECKS PASSED    : {all_passed}")
    print(f"Saved report         : {out_path}")

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()