"""Offline HTML with embedded plots and separate reusable PNG files."""

import base64
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_recall_curve, roc_curve

from .data import MARKERS
from .models import PRIMARY
from .viewer import case_viewer

NAMES = {
    "tree4": "四项 · 梯度提升树",
    "tree6": "四项 + 年龄性别 · 树",
    "age_sex": "年龄性别 · 树",
    "logistic4": "四项 · 正则 Logistic",
    "spline4": "四项 · 样条 Logistic",
    "limits_as_values": "界限当读数 · 压力测试",
}
TYPES = {
    "Liver": "肝",
    "Lung": "肺",
    "Breast": "乳腺",
    "Pancreas": "胰腺",
    "Stomach": "胃",
    "Colorectum": "结直肠",
    "Ovary": "卵巢",
    "Esophagus": "食管",
}


def save(out, name, alt):
    path = out / (name + ".png")
    plt.savefig(path, bbox_inches="tight", dpi=155, facecolor="white")
    plt.close()
    png = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{png}" alt="{alt}">'


def plots(out, preds, y, frame, seed):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for name, color in [
        ("tree4", "#087a70"),
        ("age_sex", "#8c729b"),
        ("tree6", "#224983"),
        ("logistic4", "#c26837"),
    ]:
        fpr, tpr, _ = roc_curve(y, preds[name])
        precision, recall, _ = precision_recall_curve(y, preds[name])
        axes[0].plot(fpr, tpr, color=color, label=name)
        axes[1].step(recall, precision, where="post", color=color)
    axes[0].plot([0, 1], [0, 1], "--", color="#aab6bb")
    axes[1].axhline(y.mean(), ls="--", color="#aab6bb")
    axes[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    axes[0].legend(frameon=False, loc="lower right")
    for ax in axes:
        ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.02))
        ax.grid(color="#ecf0f0")
    charts = {
        "curves": save(out, "curves", "四个模型在同一留出集上的 ROC 和精确率召回率曲线")
    }
    phi = frame[["phi_" + m for m in MARKERS]].values
    vals = frame[["value_" + m for m in MARKERS]].values
    exp = shap.Explanation(
        values=phi,
        base_values=frame.base.values,
        data=vals,
        feature_names=list(MARKERS),
    )
    # Only jitter is random. Preserve the caller's global RNG state.
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        ax = shap.plots.beeswarm(exp, show=False, plot_size=(8, 3.5), s=12, alpha=0.78)
        ax.set_xlabel("SHAP contribution (log-odds)")
        charts["beeswarm"] = save(out, "beeswarm", "四项肿标的留出集 TreeSHAP 蜂群图")
    finally:
        np.random.set_state(state)
    miss = np.flatnonzero(frame.outcome.eq("FN"))
    idx = miss[0] if len(miss) else 0
    shap.plots.waterfall(exp[int(idx)], show=False)
    charts["waterfall"] = save(out, "waterfall", "示例样本的 TreeSHAP 瀑布图")
    charts["example"] = "留出集第一个漏检样本" if len(miss) else "留出集第一个样本"
    charts["example"] += (
        f" · 行号 {frame.index[idx]} · 评分 {frame.score.iloc[idx]:.3f}"
    )
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for i, (m, ax) in enumerate(zip(MARKERS, axs.flat)):
        for k, color in [(0, "#405c92"), (1, "#c36531")]:
            mask = np.asarray(y) == k
            ax.scatter(vals[mask, i], phi[mask, i], s=12, color=color, alpha=0.52)
        ax.axhline(0, ls="--", lw=0.8, color="grey")
        unit = "ng/mL" if i < 2 else "U/mL"
        ax.set(xscale="log", xlabel=f"{m} ({unit})", ylabel="SHAP (log-odds)")
    charts["dependence"] = save(
        out, "dependence", "横轴为界限处理后的标志物值，纵轴为 SHAP 贡献"
    )
    return charts


def table(headers, rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in r) + "</tr>"
        for r in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render(
    out, audit, parts, dev, metrics, ci, preds, meta, rates, frame, seed, cutoff
):
    with plt.rc_context(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#173845",
            "axes.labelcolor": "#173845",
        }
    ):
        g = plots(out, preds, meta.cancer, frame, seed)
    stage_one = rates.loc[(rates.group == "stage") & (rates.value == "I")].iloc[0]
    p = metrics.loc[PRIMARY]
    o = ci.set_index("metric")
    n = parts["set"].value_counts()

    def interval(row, fmt=".3f"):
        return f"{row.estimate:{fmt}} [{row.lo:{fmt}}, {row.hi:{fmt}}]"

    def metric(key):
        return f"{p[key]:.1%} [{p[key + '_lo']:.1%}, {p[key + '_hi']:.1%}]"

    comparison = table(
        ["输入与模型", "开发折外 AUC", "留出 AUC", "留出 AP", "敏感度", "特异度"],
        [
            [
                NAMES.get(k, k),
                f"{dev.loc[k, 'auroc']:.3f}",
                f"{r.auroc:.3f}",
                f"{r.ap:.3f}",
                f"{r.sensitivity:.1%}",
                f"{r.specificity:.1%}",
            ]
            for k, r in metrics.iterrows()
        ],
    )
    subgroups = table(
        ["分组", "检出 / 病例", "漏检", "检出比例", "95% 区间"],
        [
            [
                TYPES.get(r.value, r.value + " 期"),
                f"{r.detected} / {r.n}",
                r.missed,
                f"{r.rate:.1%}",
                f"{r.lo:.1%} – {r.hi:.1%}",
            ]
            for r in rates.itertuples()
        ],
    )
    rows = []
    for name in ("tree4", "limits_as_values", "tree6"):
        imp = pd.read_csv(out / f"importance_{name}.csv")
        for r in imp.itertuples():
            rows.append(
                [
                    NAMES[name],
                    r.feature,
                    f"{r.mean_abs:.3f}",
                    f"{r.best_rank:.0f} – {r.worst_rank:.0f}",
                ]
            )
    ranks = table(["开发集折外解释", "特征", "平均绝对贡献", "五折名次范围"], rows)
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>四项肿标与多癌种判别 · CancerSEEK 研究复核</title>
<style>
body{{margin:auto;max-width:990px;padding:32px 4%;background:#f6f8f8;color:#173845;font:16px/1.75 system-ui,sans-serif}}
.viewer{{padding:16px;background:#eff6f6;border-radius:8px;margin:20px auto}}.viewer select{{font:inherit;margin:4px 10px;padding:4px;border:1px solid #6d9799;border-radius:4px;background:white}}header,section{{padding:clamp(18px,4vw,42px);background:white;margin-bottom:20px;border:1px solid #e1e8ea;border-radius:14px}}
header{{background:#103b44;color:white}}h1,h2,h3{{margin:0 0 14px;line-height:1.35}}
small{{color:#94ded0;letter-spacing:1px}}header p{{color:#cee2e5}}h1{{font-size:clamp(26px,4vw,38px);margin-top:16px}}
h2{{font-size:23px}}h3{{font-size:18px;margin-top:24px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px}}
.cards b{{display:block;font-size:29px;color:#9eedda}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{white-space:nowrap;padding:8px;border-bottom:1px solid #edf0f0;text-align:right;font-variant-numeric:tabular-nums}}
th:first-child,td:first-child{{text-align:left}}th{{background:#edf5f3}}.note{{padding:16px;background:#ffefdb;border-left:4px solid #ce7533}}
img{{display:block;width:100%;max-width:880px;margin:15px auto}}summary{{cursor:pointer;color:#0a706a;font-weight:bold}}a{{color:#0a706a}}
@media print{{section,header{{padding:10px}}img,tr{{break-inside:avoid}}body{{background:white}}header,.cards b,header p,small{{color:black}}}}
</style>
<header><small>CancerSEEK　 /　 PUBLIC COHORT　 /　 研究用途</small>
<h1>四项肿标能区分多少已确诊病例？</h1>
<p>AFP、CEA、CA19-9 和 CA125 · 预设浅层梯度提升树 · 内部留出 {len(meta)} 人</p>
<div class="cards"><div>AUROC<b>{p.auroc:.3f}</b></div><div>病例敏感度<b>{p.sensitivity:.1%}</b></div>
<div>对照特异度<b>{p.specificity:.1%}</b></div><div>漏检 / 病例<b>{int(p.fn)} / {int(meta.cancer.sum())}</b></div></div>
<p>主模型在 I 期病例中检出 {int(stage_one.detected)} / {int(stage_one.n)}，在健康对照中误报 {int(p.fp)} / {int(p.fp + p.tn)}。这是确诊病例与健康对照的回顾性比较。不能据此推断无症状人群的早筛表现，评分没有按体检患病率校准。</p></header>
<section><h2>01　数据与检测限</h2>
<p>共 {audit["n"]} 人，其中病例 {audit["cancer"]} 人、健康对照 {audit["controls"]} 人。按患者互斥拆分，训练 {n.train} 人、确定阈值 {n.threshold} 人、最终留出 {n.test} 人。按分期与对照分层，种子 {seed}。同一公开队列此前已用于探索性分析，留出集仅用于本次流程的内部评估。</p>
<p class="note">{audit["any_censored"]} 人有超出检测范围的记录。把实验上下限当浓度读入时，开发集折外 AUC 为 {dev.loc["limits_as_values", "auroc"]:.3f}。统一各训练折的可用范围后为 {dev.loc[PRIMARY, "auroc"]:.3f}。前一种处理只用于检查编码影响。差异不能单独证明批次效应。</p>
<p>按各项训练样本中的最大下限和最小上限截取，缺少界限时使用训练内实测极值。范围外读数统一映射到相应边界，再取自然对数。该处理为研究假设，不能替代平台间方法学比对。</p></section>
<section><h2>02　主模型与预设对照</h2>
<p>每个模型在独立阈值集以 95% 特异度为目标确定切点。表中为留出集实际表现，各模型的实际误报率不同。AP 为平均精确率，依赖本队列病例占比。</p>
{comparison}
<p>主模型 AUROC 与 95% 区间为 {interval(o.loc["tree4"])}。敏感度 {metric("sensitivity")}，特异度 {metric("specificity")}。真阳性 {int(p.tp)}、假阳性 {int(p.fp)}、真阴性 {int(p.tn)}、假阴性 {int(p.fn)}。</p>
<p>加入四项肿标后，相对年龄性别树模型的 AUC 差为 {interval(o.loc["tree6_minus_age_sex"])}。在四项上加入年龄性别后的差为 {interval(o.loc["tree6_minus_tree4"])}。病例与对照的招募差异可能贡献这些增益。区间来自固定预测的 1,000 次分层配对自助抽样，未计入重新训练的不确定性。</p>
{g["curves"]}<p>tree4 为主模型，tree6 加入年龄性别，age_sex 仅含年龄性别，logistic4 为正则 Logistic。虚线标示随机分类和留出集病例占比。</p></section>
<section><h2>03　哪些病例没有被识别？</h2>{subgroups}
<p>分癌种与分期分别汇总同一组病例，不可跨表相加。比例使用 Wilson 95% 区间，小样本结果仅作描述。</p></section>
<section><h2>04　逐样本 TreeSHAP</h2><p>蜂群图与依赖图展示主模型在留出集上的贡献。横向正贡献提高模型评分，负贡献降低评分。蜂群图每个点代表一个样本，红色为指标相对高值，蓝色为相对低值。</p>
{g["beeswarm"]}<h3>贡献随检测值的变化</h3>{g["dependence"]}
<p>横轴是统一范围后的数值，采用对数刻度。橙色为病例，蓝色为对照。边界处的聚集可能来自截取处理。</p>
<h3>{g["example"]}</h3>{g["waterfall"]}
<p>基线与各贡献之和等于原始对数几率，经 sigmoid 转换后与模型评分的最大绝对误差为 {frame.error.max():.2e}。背景分布取自训练树路径。解释针对模型输出，不作因果或临床诊断解释。</p>
{case_viewer(frame, cutoff)}
<details><summary>查看开发集五折的贡献与名次稳定性</summary>{ranks}</details></section>
<footer>数据来自 <a href="https://zenodo.org/records/7544181">DEcancer v1.0.0</a> 的 CancerSEEK 表，CC BY 4.0，Halner 等人整理。<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC6080308/">Cohen 等原研究</a>。本分析只取部分指标，重新建模。运行信息见 manifest.json 和 locked.json。</footer></html>"""
    (out / "report.html").write_text(html, encoding="utf8")
