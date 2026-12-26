"""Figures for the README, drawn only from saved evaluation outputs.

    python -m src.plots
"""

import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.config import PROCESSED_DIR, REPORTS_DIR

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
FIGURES = REPORTS_DIR / "figures"


def new_axes(title, subtitle, size=(7, 4.5)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set_title(f"{title}\n", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    return fig, ax


def leakage_audit():
    results = json.loads((REPORTS_DIR / "legacy_leakage_audit.json").read_text())["results"]
    names = list(results)[::-1]
    values = [results[n]["roc_auc"] for n in names]
    fig, ax = new_axes("ROC-AUC falls from 0.998 to 0.589 without leakage",
                       "LightGBM, 20% hold-out of the original dataset", (9.5, 3.8))
    ax.barh(names, values, height=0.5, color=BLUE)
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(values):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", color=INK, fontsize=9)
    ax.axvline(0.5, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(0.495, len(names) - 0.45, "random = 0.5", color=MUTED, fontsize=8, ha="right")
    ax.set_xlim(0, 1.08)
    ax.set_ylim(-0.5, len(names) - 0.2)
    return fig


def precision_recall(metrics, predictions):
    name = metrics["selected_model"]
    y, p, result = predictions["converted"], predictions[name], metrics["test"][name]
    precision, recall, _ = precision_recall_curve(y, p)
    keep = recall > 0.005  # the first few users make precision jump between 0 and 1
    fig, ax = new_axes(f"Precision-recall, {name}",
                       f"Test snapshot {metrics['task']['test_cutoff']}, {len(y):,} users. "
                       f"Average precision {result['average_precision']:.3f}")
    ax.plot(recall[keep], precision[keep], color=BLUE, linewidth=2)
    base, point = y.mean(), result["at_threshold"]
    ax.axhline(base, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(0.01, base + 0.012, f"no-skill = {base:.1%}", color=MUTED, fontsize=9)
    ax.plot(point["recall"], point["precision"], "o", markersize=9, color=BLUE,
            markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"threshold {point['threshold']:.3f}: precision {point['precision']:.2f}, recall {point['recall']:.2f}",
                (point["recall"], point["precision"]), xytext=(10, 8),
                textcoords="offset points", color=INK, fontsize=9)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, None))
    return fig


def calibration(metrics, predictions):
    name = metrics["selected_model"]
    y, p = predictions["converted"], predictions[name]
    bins = pd.qcut(p.rank(method="first"), 10, labels=False)
    mean = pd.DataFrame({"p": p, "y": y}).groupby(bins).mean()
    top = max(mean.max()) * 1.1
    fig, ax = new_axes(f"Calibration, {name} (after Platt scaling)",
                       f"Test snapshot {metrics['task']['test_cutoff']}, users in ten equal groups by predicted probability",
                       (6, 5))
    ax.plot([0, top], [0, top], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(top * 0.72, top * 0.79, "perfect calibration", color=MUTED, fontsize=9, ha="right")
    ax.plot(mean["p"], mean["y"], color=BLUE, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed purchase rate",
           xlim=(0, top), ylim=(0, top))
    return fig


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())
    predictions = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    figures = {"precision_recall": precision_recall(metrics, predictions),
               "calibration": calibration(metrics, predictions)}
    if (REPORTS_DIR / "legacy_leakage_audit.json").exists():
        figures["leakage_audit"] = leakage_audit()
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=150)


if __name__ == "__main__":
    main()
