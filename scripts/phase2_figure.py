"""Generate the Markdown report figure from two aggregate tables."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(folder):
    scores = pd.read_csv(folder / "metrics.csv")
    scores = scores[scores["mode"] == "locked"]
    contributions = pd.read_csv(folder / "tabpfn_shap.csv", index_col=0)
    markers = contributions.mean(axis=1).sort_values(ascending=False).index
    models = ["tree4", "XGBoost", "LightGBM", "CatBoost", "TabPFN"]
    ink, teal, orange = "#142F46", "#007B79", "#B84A16"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.subplots_adjust(left=0.081, right=0.975, bottom=0.22, top=0.70, wspace=0.47)
    fig.text(
        0.014,
        0.895,
        "Detection of early-stage cancer",
        color=ink,
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.015,
        0.812,
        "CancerSEEK   /   Internal holdout   •   203 controls   •   Locked thresholds   •   Bars on points show Wilson 95% intervals",
        color=ink,
        fontsize=11,
    )
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=6, labelcolor=ink)
        ax.grid(axis="x", color="#E1E7EA", linewidth=0.8)
        ax.set_axisbelow(True)
    for stage, color, offset, label in [
        ("I", teal, -0.14, "Stage I   (n = 50)"),
        ("II", orange, 0.14, "Stage II   (n = 125)"),
    ]:
        for ax, t in zip(axes[:2], [0.95, 0.99]):
            block = scores[scores.target == t].set_index("model").loc[models]
            rate = block[f"{stage}_rate"]
            err = np.array([rate - block[f"{stage}_lo"], block[f"{stage}_hi"] - rate])
            ax.errorbar(
                100 * rate,
                np.arange(5) + offset,
                xerr=100 * err,
                fmt="o" if stage == "I" else "s",
                lw=1.7,
                ms=6,
                color=color,
                capsize=3,
                label=label,
            )
            ax.set(
                yticks=range(5),
                yticklabels=["Baseline", *models[1:]],
                ylim=(4.55, -0.55),
                xlim=(0, 100),
                xticks=range(0, 101, 20),
            )
            ax.set_xlabel("Sensitivity (%)", color=ink, labelpad=10)
            ax.set_title(
                f"{t:.0%} specificity target",
                loc="left",
                color=ink,
                fontweight="bold",
                pad=13,
            )
        axes[2].barh(
            np.arange(6) + offset, contributions.loc[markers, stage], 0.25, color=color
        )
    axes[2].set(
        yticks=range(6),
        yticklabels=markers,
        ylim=(5.5, -0.5),
        xlim=(0, 0.31),
        xticks=[0, 0.1, 0.2, 0.3],
    )
    axes[2].set_title(
        "TabPFN  /  Six markers", loc="left", color=ink, fontweight="bold", pad=13
    )
    axes[2].set_xlabel("Mean absolute SHAP (score units)", color=ink, labelpad=10)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.005, 0.012),
        frameon=False,
        ncol=2,
        fontsize=11,
    )
    fig.text(
        0.53,
        0.046,
        "Baseline uses four markers. All four new models use six.",
        color=ink,
        fontsize=10,
    )
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
