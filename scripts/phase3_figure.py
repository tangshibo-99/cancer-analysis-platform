"""Plot aggregate results only. Requires a Chinese font (e.g. Noto Sans CJK SC)."""

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def plot(folder):
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (
            f
            for f in [
                "Noto Sans CJK SC",
                "Hiragino Sans GB",
                "Microsoft YaHei",
                "PingFang HK",
            ]
            if f in available
        ),
        None,
    )
    if font is None:
        raise RuntimeError("Install Noto Sans CJK SC to regenerate the figure.")
    ink, teal, orange, grid = "#19334b", "#007974", "#ad4813", "#d9e5ea"
    plt.rcParams.update(
        {
            "font.family": font,
            "text.color": ink,
            "axes.labelcolor": ink,
            "font.size": 12,
        }
    )
    scores = pd.read_csv(folder / "seoul.csv")
    batch = pd.read_csv(folder / "batches.csv")
    batch = batch[
        (batch.method == "compact")
        & (batch["mode"] == "locked")
        & (batch.target == 0.95)
    ]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.12]}
    )
    fig.subplots_adjust(left=0.065, bottom=0.19, top=0.7, right=0.955, wspace=0.39)
    fig.text(0.025, 0.893, "韩国血清队列   /   三项模型的外部验证", fontsize=20)
    fig.text(
        0.025,
        0.81,
        "CA19-9、CA15-3、HGF     ·     181 名健康对照，89 名 I 期和 95 名 II 期病例     ·     模型与阈值在 CancerSEEK 锁定",
        fontsize=12,
    )
    for ax in (left, right):
        ax.tick_params(length=0, colors=ink, pad=6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    left.set_title("同一阈值在不同批次的误报比例", loc="left", pad=13, fontsize=14)
    left.bar(batch.batch, batch.fp / batch.n_control, color=teal, width=0.63)
    left.axhline(0.05, color=orange, linestyle="--", lw=1.5)
    for b in batch.itertuples():
        left.text(
            b.batch,
            b.fp / b.n_control + 0.012,
            f"{b.fp}/{b.n_control}",
            ha="center",
            fontsize=10,
        )
    left.set(xticks=range(1, 9), ylim=(0, 0.76), xlabel="Luminex 检测批次")
    left.yaxis.set_major_formatter(PercentFormatter(1, 0))
    left.grid(axis="y", color=grid)
    right.set_title("目标特异度与实际检出表现", loc="left", pad=13, fontsize=14)
    for target, color, dy, label in [
        (0.95, teal, -0.17, "95% 目标"),
        (0.99, orange, 0.17, "99% 目标"),
    ]:
        r = scores[
            (scores.method == "compact")
            & (scores["mode"] == "locked")
            & (scores.target == target)
        ].iloc[0]
        for j, key in enumerate(["specificity", "I", "II"]):
            p = r[key + "_rate"]
            right.errorbar(
                p,
                j + dy,
                xerr=[[p - r[key + "_lo"]], [r[key + "_hi"] - p]],
                color=color,
                fmt="o",
                capsize=3,
                ms=7,
                lw=2,
                label=label if j == 0 else None,
            )
            right.text(
                r[key + "_hi"] + 0.028, j + dy, f"{p:.1%}", va="center", fontsize=11
            )
    right.set(
        yticks=[0, 1, 2],
        yticklabels=["实际特异度", "I 期检出率", "II 期检出率"],
        ylim=(2.48, -0.48),
        xlim=(0, 1.21),
        xticks=np.arange(0, 1.1, 0.2),
    )
    right.grid(axis="x", color=grid)
    right.xaxis.set_major_formatter(PercentFormatter(1, 0))
    right.legend(
        loc="lower center", bbox_to_anchor=(0.48, -0.37), frameon=False, ncol=2
    )
    fig.text(
        0.027,
        0.035,
        "左图采用 95% 目标阈值，虚线表示 5% 误报率。右图线段为 Wilson 95% 区间。",
        fontsize=10,
    )
    fig.savefig(folder / "comparison.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
