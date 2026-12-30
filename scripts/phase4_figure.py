"""Reproduce the HGF comparison from aggregate metrics, no raw data required."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter


def plot(folder):
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next(
        (
            name
            for name in [
                "Noto Sans CJK SC",
                "Hiragino Sans GB",
                "PingFang HK",
                "Microsoft YaHei",
            ]
            if name in available
        ),
        None,
    )
    if font is None:
        raise RuntimeError(
            "Install Noto Sans CJK SC or another supported Chinese font."
        )
    ink = "#143144"
    plt.rcParams.update(
        {
            "font.family": font,
            "text.color": ink,
            "axes.labelcolor": ink,
            "font.size": 12,
        }
    )
    d = pd.read_csv(folder / "metrics.csv")
    d = d[(d.study == "transfer") & (d["mode"] == "conservative")].set_index(
        ["target", "method"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.subplots_adjust(top=0.69, bottom=0.22, left=0.135, right=0.965, wspace=0.51)
    fig.text(0.035, 0.89, "HGF 与早期癌症检出率", fontsize=21)
    fig.text(
        0.035,
        0.805,
        "韩国血清队列    /    I 期 89 人，II 期 95 人，健康对照 181 人    /    用其余七批对照确定保守阈值",
        fontsize=12,
    )
    labels = ["去掉 HGF", "保留 HGF", "同批校准 HGF"]
    for ax, t in zip(axes, [0.95, 0.99]):
        rows = d.loc[t].loc[["without", "four", "local"]]
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#deeaef")
        ax.set_title(f"特异度目标 {t:.0%}", loc="left", color=ink, fontsize=15, pad=14)
        for j, (stage, color) in enumerate([("I", "#00796e"), ("II", "#ad4c18")]):
            y = np.arange(3) + (0.15 if j else -0.15)
            a = rows[stage + "_rate"]
            ax.errorbar(
                a,
                y,
                xerr=[a - rows[stage + "_lo"], rows[stage + "_hi"] - a],
                fmt="o" if j == 0 else "s",
                color=color,
                ms=7,
                lw=1.8,
                capsize=3,
                label=stage + " 期",
            )
            for pos, rate, high in zip(y, a, rows[stage + "_hi"]):
                ax.text(
                    high + 0.017,
                    pos,
                    f"{rate:.1%}",
                    color=color,
                    va="center",
                    fontsize=11,
                )
        ax.set(
            ylim=(2.45, -0.48),
            xlim=(0, 0.78),
            xticks=[0, 0.2, 0.4, 0.6],
            yticks=np.arange(3),
            yticklabels=[
                f"{label}\n实际 {spec:.2%}"
                for label, spec in zip(labels, rows.specificity_rate)
            ],
        )
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlabel("检出率", labelpad=7)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.018, 0.018),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.272,
        0.052,
        "三项基础组合为 CA19-9、CA15-3、CEA。线段为 Wilson 95% 区间。左上组三项模型未达标。",
        fontsize=11,
    )
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
