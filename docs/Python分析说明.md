# Python 分析说明 · CancerSEEK

[运行方法](../README.md) · [模型配置](../src/tumorml/models.py) · [评估流程](../src/tumorml/study.py)

## 本轮结论

2026-12-30 在 Python 3.9.6 和锁定依赖下完成一次内部研究复核。主模型预先指定为四项梯度提升树。同一公开队列此前已用于探索性分析，因此这次留出可以检查新流程向未参与该次训练的样本推广的表现，不能代替未接触过的外部队列。代码只接收指定公开压缩包。

| 模型 | 开发集折外 AUROC | 留出 AUROC | 留出敏感度 | 留出特异度 |
|---|---:|---:|---:|---:|
| 仅年龄性别的树 | 0.7165 | 0.7270 | 18.3% | 93.1% |
| 四项正则 Logistic | 0.7395 | 0.7256 | 29.8% | 96.1% |
| 四项样条 Logistic | 0.7473 | 0.7113 | 35.3% | 96.1% |
| **四项梯度提升树** | **0.7376** | **0.7155** | **36.1%** | **96.6%** |
| 四项加年龄性别的树 | 0.8299 | 0.8349 | 33.7% | 97.0% |

- 主模型留出 AUROC 的 95% 区间为 0.668–0.761。检出 91/252，漏检 161/252，健康对照误报 7/203。I、II、III 期分别检出 9/50、39/125、43/77。I 期检出比例 18.0%，Wilson 95% 区间 9.8%–30.8%。
- 六项树相对仅年龄性别树的 AUROC 差值为 +0.108，配对区间 +0.062 至 +0.155。六项树在本次锁定的切点检出 85 例，四项树为 91 例。不同模型实际误报数不完全相同，不能据此断定在同一特异度下哪个模型更好。
- 四项树开发集各折的平均绝对 SHAP 排名均为 CEA、CA125、CA19-9、AFP。六项树的年龄贡献最大。病例与对照构成差异可能影响结果，不能由此判断年龄或肿标的因果作用。
- 不区分检测限与实测浓度的对照在开发集达到 0.9319，最高平均绝对贡献变为 CA125。该方法只用于压力测试，未用于最终留出评估。两种处理间的差距提示需要独立批次或平台资料排查测量偏倚。

## 数据和处理细节

[DEcancer v1.0.0](https://zenodo.org/records/7544181) 中的 CancerSEEK 部分来自 [Cohen 等，Science 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6080308/)。本研究提取四项血浆指标，独立定义算法和结局。原始数据为临床发现病例与健康对照，缺少代表性无症状筛查人群，不能从该队列估算体检场景的绝对患癌风险或真实阳性预测值。

1. 固定版本和 SHA-256 校验。S4 的 Plasma sample ID 与 S6 的 Sample ID 一对一匹配，检查分期、癌种和临床患者编号的唯一性。重复患者直接停止。两表的患者编号字符串有 857 处不一致，S6 中有重复占位标记，因此不能按 S6 患者编号去重。输出行号为按样本键排序后从 0 开始的内部索引，仅在本数据版本有效。
2. `Normal` 编为 0，已列明的八种癌症编为 1。癌种、分期、ID、原研究评分和检验判定均不能作模型输入。首版严格拒绝缺失、意外格式、未知结局和单位不符的列名，不支持由数值猜测单位。
3. 依据 [Table S6 脚注的公开副本](https://github.com/asifzubair/cancerseek-reanalysis/blob/main/data/NIHMS982921-supplement-Tables_S1_to_S11.xlsx)，单星表示低于本次实验下限，双星表示高于上限。AFP 与 CEA 从 pg/mL 除以 1000 转成 ng/mL，CA19-9 与 CA125 使用 U/mL。
4. 对每个训练折分别取单星中最高的检测下限和双星中最低的检测上限。某侧无标记时，改用本折未标记值的对应极值。普通读数裁剪到区间内，单星和双星分别映射到两端，再取自然对数。这一简化处理损失了一部分测量信息，界限信息也可能残留。需要在有明确检测批次和试剂资料时继续验证。它不构成跨仪器标准化。
5. 对照分支 `limits_as_values` 保留标记后的数字，不进行范围映射。它与四项主树使用相同五折和超参数。此前报告中的单星中位数方法、队列范围和本轮不同，分数不宜直接相减。

## 训练、锁定和解释

- 固定种子 1234。以对照和 I、II、III 期为层，先留出约 25%，再从其余样本划出 25% 确定阈值。临床表每人一行。训练 1,021 人，阈值 341 人，最终留出 455 人。
- 四个单项基线为统一范围后的浓度，越高表示评分越高。正则 Logistic 和三次 B 样条 Logistic 通过内层三折 AUROC 对四个正则强度选优。转换和标准化均在管道内拟合。梯度提升树固定 100 棵、最大深度 2、最小叶节点 20、学习率 0.05。所有方法在相同的外层五折上产生折外预测。
- 用全部训练样本重拟合后，依据阈值集对照分数选取经验特异度至少 95% 的切点。排序后取第 ⌈0.95n⌉ 个对照分数的下一个更大浮点值作为闭区间下界，遇并列时保守处理。使用完整精度，勿从界面四舍五入结果手工重建阈值。不可在留出集重新调阈值。
- 混淆矩阵以癌症为阳性。AP 指平均精确率。病例和对照分层、模型间按同一行配对，固定留出预测重抽样 1,000 次得到 AUC 及差值的百分位区间。检出率和特异度采用 Wilson 区间。未估计模型重训和阈值选择带来的额外不确定性。
- [TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) 使用训练树路径分布与原始输出。基线加各项贡献等于对数几率，经过 sigmoid 应重建评分。两项逐行校验的绝对容差均为 1e-7，失败终止。图中标志物值已换算单位和处理界限，模型实际输入取了对数。个体贡献不能解释为患癌概率变化的百分点。

## 输出字典

| 文件 | 用途 |
|---|---|
| `report.html`、四张 PNG | 可离线查看。按预测分组和行号切换逐例 SHAP 表，静态瀑布图固定展示首个漏检样本 |
| `manifest.json`、`splits.csv` | 数据校验值、环境和源文件摘要、各行分区及外层折号。非训练分区折号为 −1 |
| `development.csv`、`folds.json`、`oof_predictions.csv` | 合并折外表现、分折范围和调参结果、折外分数 |
| `oof_shap_*.csv`、`importance_*.csv` | 每个开发样本仅由未见过它的折模型解释。报告平均绝对值与跨折名次范围 |
| `threshold_predictions.csv`、`locked.json`、`tree4.joblib` | 阈值集预测、每个方法的固定切点及主模型完整处理管道。单项切点使用换算后浓度，多项切点使用模型评分 |
| `holdout.csv`、`paired_auc.csv`、`case_rates.csv` | 留出表现、配对差与区间、分期和癌种检出数 |
| `test_predictions.csv`、`test_shap.csv`、`error_shap.csv` | 测试预测、主模型逐样本解释、按真阳性等四类分组的平均绝对贡献 |

贡献文件中 `flag_*` 为原表检测状态，0 表示普通数值，1 表示低于下限，2 表示高于上限。`value_*` 为进入对数变换之前的数值，`phi_*` 为贡献，`base` 为基线，`margin` 为重建的对数几率，`error` 为重建评分与模型评分的绝对差。

## 离线复核已保存模型

仅加载自己生成的可信 joblib，使用相同依赖环境。以下示例在仓库根目录执行，将路径改为对应的运行目录。数据加载默认不联网。

```python
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from tumorml.data import load
from tumorml.explain import explain

folder = Path("artifacts/cancerseek-20261230")
bundle = joblib.load(folder / "tree4.joblib")
d = load("data/cancerseek.zip")
held = pd.read_csv(folder / "test_predictions.csv", index_col="row")
x = d.inputs.loc[held.index, bundle["features"]]
model = bundle["model"]
positive = list(model.classes_).index(bundle["positive"])
scores = model.predict_proba(x)[:, positive]
np.testing.assert_allclose(scores, held.tree4, atol=1e-12, rtol=0)
explanations = explain(model, x, scores)
print(len(scores), (scores >= bundle["cutoff"]).sum(), explanations.error.max())
```

该接口的列名和单位遵循已锁定的公开表结构。没有验证其他试剂、平台或血清数据的可迁移性。
