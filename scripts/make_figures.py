#!/usr/bin/env python3
"""Generate publication figures from results artifacts (matplotlib only).

Reads: results/test_eval.json, results/ablations.csv, artifacts/*/loss_history.json
Writes: results/figures/*.png (300 dpi, publication-grade)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinytoolcaller_rx import config  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = config.RESULTS_DIR / "figures"


def fig_headline(test_eval_path: Path) -> None:
    with open(test_eval_path) as f:
        res = json.load(f)
    levels = ["json_valid", "tool_exact", "args_exact"]
    labels = ["JSON valid", "Tool exact", "Args exact (O-FME)"]
    base = [res["summary_base"][k] * 100 for k in levels]
    tuned = [res["summary"][k] * 100 for k in levels]
    ci = [res["stats"][k]["ci_a"] for k in levels]
    err = [[(t - c[0]) * 100 for t, c in zip(tuned, ci)],
           [(c[1] - t) * 100 for t, c in zip(tuned, ci)]]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(levels))
    ax.bar([i - 0.2 for i in x], base, 0.4, label="Base (untrained)", color="#999")
    ax.bar([i + 0.2 for i in x], tuned, 0.4, yerr=err, capsize=4,
           label="RX tuned (95% CI)", color="#2563eb")
    for i, v in enumerate(tuned):
        ax.text(i + 0.2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Held-out test accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.set_title("O-FME levels on the held-out test set (n=1,000, greedy)")
    fig.tight_layout()
    fig.savefig(OUT / "headline.png", dpi=300)


def fig_loss(adapter_dirs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for d in adapter_dirs:
        hist_file = d / "loss_history.json"
        if not hist_file.exists():
            continue
        with open(hist_file) as f:
            hist = json.load(f)
        steps = [h["step"] for h in hist]
        losses = [h["loss"] for h in hist]
        ax.plot(steps, losses, label=d.name, linewidth=1.2)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("train loss")
    ax.set_title("Training loss curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "loss_curves.png", dpi=300)


def fig_ablations(csv_path: Path) -> None:
    if not csv_path.exists():
        return
    rows = list(csv.DictReader(open(csv_path)))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, axis, xlabel in zip(
            axes, ["lora_r", "train_size", "epochs"],
            ["LoRA rank", "Train examples", "Epochs"]):
        groups = {}
        for r in rows:
            groups.setdefault(r[axis], []).append(float(r["args_exact"]) * 100)
        vals = []
        for k in sorted(groups, key=lambda s: float(s)):
            vals.append((k, sum(groups[k]) / len(groups[k])))
        ax.bar([k for k, _ in vals], [v for _, v in vals], color="#2563eb")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("val O-FME (%)")
        ax.set_ylim(0, 100)
    fig.suptitle("Ablations (validation only — test untouched)")
    fig.tight_layout()
    fig.savefig(OUT / "ablations.png", dpi=300)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (config.RESULTS_DIR / "test_eval.json").exists():
        fig_headline(config.RESULTS_DIR / "test_eval.json")
    fig_loss(sorted((config.ARTIFACT_DIR).glob("ablation_*")))
    fig_ablations(config.RESULTS_DIR / "ablations.csv")
    print(f"✅ figures -> {OUT}")


if __name__ == "__main__":
    main()
