"""Statistical analysis and publication-quality figures for rlvr-micro.

Reads all 7 per-model metric folders under `results/metrics/`, computes:
  - Exact Wilson 95% confidence intervals for greedy pass@1
  - Two-sided Fisher's exact tests (conservative unpaired comparison, noted
    explicitly because per-problem _preds.jsonl files are not tracked in Git)
  - Summary CSV & JSON reports
  - Four 300-DPI figures (.png and vector .pdf) in `results/figures/`
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import fisher_exact


METRICS_DIR = Path("results/metrics")
FIGURES_DIR = Path("results/figures")

MODELS: list[dict[str, str]] = [
    {"id": "m0_base", "label": "M0 Base", "color": "#7f8c8d"},
    {"id": "m1_sft", "label": "M1 SFT", "color": "#2980b9"},
    {"id": "m2_base_grpo_stable", "label": "M2 Base→GRPO", "color": "#8e44ad"},
    {"id": "m3_sft_grpo", "label": "M3 GRPO (5e-5)", "color": "#e74c3c"},
    {"id": "m3_sft_grpo_stable", "label": "M3_s GRPO (5e-6)", "color": "#27ae60"},
    {"id": "m4_sft_dr_grpo_stable", "label": "M4_s Dr. GRPO", "color": "#16a085"},
    {"id": "m5_sft_spurious_stable", "label": "M5_s Spurious", "color": "#f39c12"},
]

COMPARISONS: list[tuple[str, str, str]] = [
    ("m3_sft_grpo_stable", "m1_sft", "Gap C/A: M3_stable vs M1 (SFT)"),
    ("m4_sft_dr_grpo_stable", "m1_sft", "Gap B/C: M4_stable (Dr. GRPO) vs M1 (SFT)"),
    ("m3_sft_grpo_stable", "m4_sft_dr_grpo_stable", "Gap B: M3_stable (Vanilla) vs M4_stable (Dr. GRPO)"),
    ("m3_sft_grpo_stable", "m5_sft_spurious_stable", "Gap A: M3_stable (Real) vs M5_stable (Spurious)"),
    ("m4_sft_dr_grpo_stable", "m5_sft_spurious_stable", "Gap A: M4_stable (Real) vs M5_stable (Spurious)"),
    ("m5_sft_spurious_stable", "m1_sft", "Gap A: M5_stable (Spurious) vs M1 (SFT)"),
    ("m3_sft_grpo_stable", "m3_sft_grpo", "Stability: M3_stable (5e-6) vs M3 (5e-5)"),
    ("m3_sft_grpo_stable", "m2_base_grpo_stable", "Gap C: M3_stable (SFT+RL) vs M2_stable (Base+RL)"),
]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (p_hat, lower, upper) for an exact Wilson 95% confidence interval."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def rolling_mean(values: list[float], window: int = 15) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def load_eval(model_id: str, split: str) -> dict[str, Any]:
    path = METRICS_DIR / model_id / f"{model_id}_{split}.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_train_log(model_id: str) -> dict[str, Any] | None:
    path = METRICS_DIR / model_id / f"{model_id}_train_log.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIGURES_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "figure.facecolor": "white",
        }
    )


def plot_fig1_greedy_ci(evals: dict[str, dict[str, dict[str, Any]]]) -> None:
    labels = [m["label"] for m in MODELS]
    x = np.arange(len(MODELS))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for offset, split, color, title in [
        (-width / 2, "test_id", "#2c3e50", "In-Distribution (test_id, 3–4 nums)"),
        (width / 2, "test_ood", "#1abc9c", "Out-of-Distribution (test_ood, 5 nums)"),
    ]:
        means, err_lo, err_hi = [], [], []
        for m in MODELS:
            d = evals[m["id"]][split]
            n = int(d["n_problems"])
            k = int(d["greedy_error_breakdown"].get("ok", 0))
            p, lo, hi = wilson_ci(k, n)
            means.append(p * 100.0)
            err_lo.append((p - lo) * 100.0)
            err_hi.append((hi - p) * 100.0)

        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=[err_lo, err_hi],
            capsize=3.5,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            label=title,
            error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
        )
        for b, val in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 1.8 if val < 45 else val + 6.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Greedy pass@1 (%)")
    ax.set_ylim(0, 68)
    ax.set_title("Greedy pass@1 Accuracy with Exact Wilson 95% Confidence Intervals (n = 300 per split)")
    ax.legend(loc="upper left")
    save_fig(fig, "fig1_greedy_accuracy_ci")


def plot_fig2_pass_at_k(evals: dict[str, dict[str, dict[str, Any]]]) -> None:
    ks = [1, 2, 4, 8]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=False)
    markers = ["o", "s", "v", "x", "^", "D", "P"]

    for ax, split, title in [
        (axes[0], "test_id", "In-Distribution (test_id, 3–4 numbers)"),
        (axes[1], "test_ood", "Out-of-Distribution (test_ood, 5 numbers)"),
    ]:
        for m, mk in zip(MODELS, markers):
            pk = evals[m["id"]][split]["sampled_pass_at_k"]
            ys = [pk[f"pass@{k}"] * 100.0 for k in ks]
            lw = 2.6 if m["id"] in ("m1_sft", "m3_sft_grpo_stable", "m4_sft_dr_grpo_stable") else 1.6
            ls = "--" if m["id"] in ("m3_sft_grpo", "m5_sft_spurious_stable", "m2_base_grpo_stable") else "-"
            ax.plot(ks, ys, marker=mk, linewidth=lw, linestyle=ls, color=m["color"], label=m["label"], markersize=6)

        ax.set_xticks(ks)
        ax.set_xlabel("k (sampling attempts)")
        ax.set_ylabel("Unbiased pass@k (%)")
        ax.set_title(title)

    # Annotate the ID pass@1 -> pass@8 crossover directly
    axes[0].annotate(
        "Crossover: M1 (73.7%) > M3_s (71.0%)",
        xy=(8, 73.7),
        xytext=(4.3, 76.5),
        arrowprops={"arrowstyle": "->", "color": "#2980b9", "lw": 1.0},
        fontsize=8,
        fontweight="bold",
        color="#1f4e78",
    )
    axes[0].set_ylim(-2, 84)
    axes[1].set_ylim(-1, 28)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Reasoning Boundary Curves: Unbiased pass@k (n = 8 samples/problem, T = 0.8)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig2_pass_at_k_curves")


def plot_fig3_training_dynamics(train_logs: dict[str, dict[str, Any]]) -> None:
    rl_models = [m for m in MODELS if m["id"] in train_logs and m["id"] != "m1_sft"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    for m in rl_models:
        hist = train_logs[m["id"]]["history"]
        steps = [h["step"] for h in hist]
        acc = [h["correct_rate"] * 100.0 for h in hist]
        kl = [h["kl_div"] for h in hist]
        toks = [h["mean_tokens"] for h in hist]

        lw = 2.2 if m["id"] in ("m3_sft_grpo_stable", "m4_sft_dr_grpo_stable", "m3_sft_grpo") else 1.7
        axes[0].plot(steps, rolling_mean(acc, 20), color=m["color"], linewidth=lw, label=m["label"])
        axes[1].plot(steps, rolling_mean(kl, 20), color=m["color"], linewidth=lw, label=m["label"])
        axes[2].plot(steps, rolling_mean(toks, 20), color=m["color"], linewidth=lw, label=m["label"])

    axes[0].set_title("In-Training Correct Rate (%)")
    axes[0].set_xlabel("RL Step")
    axes[0].set_ylabel("Correct Rate (%, 20-step avg)")
    axes[0].text(0.03, 0.93, "Note: M5_s = random coin flip", transform=axes[0].transAxes, fontsize=7.5, color="#b76e00")

    axes[1].set_title("KL Divergence vs. Reference")
    axes[1].set_xlabel("RL Step")
    axes[1].set_ylabel("KL Divergence (20-step avg)")

    axes[2].set_title("Mean Completion Length")
    axes[2].set_xlabel("RL Step")
    axes[2].set_ylabel("Tokens (20-step avg)")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("GRPO Training Dynamics Across All 5 RL Runs (Smoothed, 20-Step Window)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig3_grpo_training_dynamics")


def plot_fig4_error_modes(evals: dict[str, dict[str, dict[str, Any]]]) -> None:
    categories = [
        ("ok", "Correct (ok)", "#27ae60"),
        ("wrong_value", "Wrong Value", "#3498db"),
        ("invalid_numbers_used", "Invalid Numbers", "#f39c12"),
        ("syntax_error", "Syntax Error", "#e74c3c"),
        ("disallowed_node", "Disallowed / Echo '...'", "#8e44ad"),
        ("other", "Format / Tag / Other", "#95a5a6"),
    ]
    known = {c[0] for c in categories if c[0] != "other"}

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    x = np.arange(len(MODELS))
    labels = [m["label"] for m in MODELS]

    for ax, split, title in [
        (axes[0], "test_id", "test_id Sampled Errors (n = 2,400)"),
        (axes[1], "test_ood", "test_ood Sampled Errors (n = 2,400)"),
    ]:
        bottom = np.zeros(len(MODELS))
        for key, display_name, color in categories:
            pcts = []
            for m in MODELS:
                eb = evals[m["id"]][split]["sampled_error_breakdown"]
                total = sum(eb.values())
                if key == "other":
                    cnt = sum(v for k, v in eb.items() if k not in known)
                else:
                    cnt = eb.get(key, 0)
                pcts.append(100.0 * cnt / total)
            vals = np.asarray(pcts)
            ax.bar(x, vals, bottom=bottom, color=color, edgecolor="white", linewidth=0.5, label=display_name)
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("Share of Sampled Completions (%)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.10))
    fig.suptitle("Failure-Mode Distribution Across All 7 Models (300 Problems × 8 Samples)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig4_error_modes_sampled")


def main() -> None:
    make_style()
    evals: dict[str, dict[str, dict[str, Any]]] = {}
    train_logs: dict[str, dict[str, Any]] = {}

    for m in MODELS:
        mid = m["id"]
        evals[mid] = {
            "test_id": load_eval(mid, "test_id"),
            "test_ood": load_eval(mid, "test_ood"),
        }
        tl = load_train_log(mid)
        if tl is not None:
            train_logs[mid] = tl

    # 1) Build exact Wilson 95% CIs + summary CSV
    csv_rows: list[dict[str, Any]] = []
    ci_summary: dict[str, dict[str, Any]] = {}
    for m in MODELS:
        mid = m["id"]
        ci_summary[mid] = {}
        for split in ("test_id", "test_ood"):
            d = evals[mid][split]
            n = int(d["n_problems"])
            k = int(d["greedy_error_breakdown"].get("ok", 0))
            p, lo, hi = wilson_ci(k, n)
            pk = d["sampled_pass_at_k"]
            ci_summary[mid][split] = {
                "correct": k,
                "n": n,
                "greedy_pass_at_1": round(p, 6),
                "ci95_low": round(lo, 6),
                "ci95_high": round(hi, 6),
                "sampled_pass_at_1": pk["pass@1"],
                "sampled_pass_at_8": pk["pass@8"],
            }
            csv_rows.append(
                {
                    "model_id": mid,
                    "label": m["label"],
                    "split": split,
                    "greedy_ok": k,
                    "n": n,
                    "greedy_pass1": round(p, 6),
                    "ci95_low": round(lo, 6),
                    "ci95_high": round(hi, 6),
                    "sampled_pass1": pk["pass@1"],
                    "sampled_pass2": pk["pass@2"],
                    "sampled_pass4": pk["pass@4"],
                    "sampled_pass8": pk["pass@8"],
                    "sampled_format_ok": d["sampled_format_ok_rate"],
                    "sampled_truncated": d["sampled_truncated_rate"],
                    "greedy_tok_all": d["greedy_mean_tokens_all"],
                    "greedy_tok_ok": d["greedy_mean_tokens_correct"],
                    "greedy_tok_wrong": d["greedy_mean_tokens_wrong"],
                }
            )

    csv_path = METRICS_DIR / "summary_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # 2) Run two-sided Fisher's exact tests on greedy pass@1 counts
    pairwise_tests: list[dict[str, Any]] = []
    print("=== Pairwise Two-Sided Fisher's Exact Tests (Greedy pass@1, n=300) ===")
    for a, b, desc in COMPARISONS:
        for split in ("test_id", "test_ood"):
            da = evals[a][split]
            db = evals[b][split]
            na, nb = int(da["n_problems"]), int(db["n_problems"])
            ka = int(da["greedy_error_breakdown"].get("ok", 0))
            kb = int(db["greedy_error_breakdown"].get("ok", 0))
            odds, pval = fisher_exact([[ka, na - ka], [kb, nb - kb]], alternative="two-sided")
            diff_pp = (ka / na - kb / nb) * 100.0
            row = {
                "comparison": desc,
                "model_a": a,
                "model_b": b,
                "split": split,
                "k_a": ka,
                "k_b": kb,
                "diff_pp": round(diff_pp, 2),
                "odds_ratio": round(float(odds), 4) if math.isfinite(float(odds)) else None,
                "p_value": float(pval),
                "significant_0_05": bool(pval < 0.05),
            }
            pairwise_tests.append(row)
            sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
            print(f"  [{split:<8}] {desc:<52} {ka:>3} vs {kb:>3} ({diff_pp:+6.2f} pp) | p={pval:.4g} {sig}")

    stats_path = METRICS_DIR / "statistical_summary.json"
    payload = {
        "note": (
            "Wilson 95% CIs and conservative unpaired two-sided Fisher's exact tests "
            "computed from tracked summary counts (n=300 per split). Per-problem paired "
            "McNemar's tests require raw _preds.jsonl files kept outside Git."
        ),
        "wilson_95_ci": ci_summary,
        "pairwise_fisher_exact": pairwise_tests,
    }
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # 3) Generate all 4 publication-quality figures
    plot_fig1_greedy_ci(evals)
    plot_fig2_pass_at_k(evals)
    plot_fig3_training_dynamics(train_logs)
    plot_fig4_error_modes(evals)

    print(f"\nSaved CSV    : {csv_path}")
    print(f"Saved stats  : {stats_path}")
    print(f"Saved charts : {FIGURES_DIR}/fig1..fig4.(png|pdf)")


if __name__ == "__main__":
    main()