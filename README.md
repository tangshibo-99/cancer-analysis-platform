# 多癌种肿瘤标志物研究 · TumorML

TumorML 用 Python 研究多癌种肿瘤标志物组合，比较 95% 和 99% 特异度目标下 I、II 期癌症的检出率。项目包含公开数据校验、模型训练、SHAP 解释、跨队列验证和批次校准。

**仅用于研究。** 数据为确诊病例和健康对照。结果不能直接解释为体检早筛性能、个人患癌概率或诊疗建议。当前只支持经校验的公开版本，不接收院内患者文件。

[研究方法和结果字段](docs/Python分析说明.md) · [模块导航](README.zh-CN.md) · [Python 源码](src/tumorml) · [测试](tests)

## 公开数据与字段对照

[多癌种肿瘤标志物患者级数据集搜寻与核验报告](docs/多癌种肿瘤标志物数据集搜寻报告.md) 按 31 个目标字段梳理数据来源，涵盖 9 项基本信息与生活方式、20 项肿瘤标志物和 2 项结局。报告列出的候选队列与已接入模型的队列范围不同，实际训练和验证数据见各阶段报告。

[字段与单位](docs/多癌种肿瘤标志物数据集搜寻报告.md#二目标-31-字段清单与编码基准) · [逐项查找标志物](docs/多癌种肿瘤标志物数据集搜寻报告.md#五20-个目标标志物逐项状态总表) · [受控数据申请](docs/多癌种肿瘤标志物数据集搜寻报告.md#六基本字段与受控申请渠道b-级字典核实) · [跨库合并注意事项](docs/多癌种肿瘤标志物数据集搜寻报告.md#八跨库合并建模前必须锁死的-12-条铁律)

## 快速运行

在仓库根目录使用 Python 3.11 和 uv 安装完整研究环境。以下命令复现第四阶段的 HGF 分析并运行测试。

```bash
UV_PROJECT_ENVIRONMENT=.venv-phase2 uv sync --locked --python 3.11 --extra phase3 --extra test
bash run_phase2.sh --phase4 --download --out artifacts/hgf-study
bash run_phase2.sh --test -q
```

结果写入 `artifacts/hgf-study/`。再次运行时指定新的输出目录。已有数据缓存时可以去掉 `--download`。各阶段可独立运行。

| 阶段 | 分析内容 | 入口 |
|---|---|---|
| [一](docs/Python分析说明.md) | 基线模型、TreeSHAP、离线 HTML 报告 | `PYTHON=.venv-phase2/bin/python bash run.sh` |
| [二](docs/phase2/README.md) | 四模型比较与组合筛选 | `bash run_phase2.sh` |
| [三](docs/phase3/README.md) | 常规肿标与外部验证 | `bash run_phase2.sh --phase3 --external` |
| [四](docs/phase4/README.md) | HGF 校准与去除实验 | `bash run_phase2.sh --phase4` |

第二至第四阶段需指定 `--out`，首次下载需加 `--download`。第二、第三阶段使用 [TabPFN v2 权重](https://huggingface.co/Prior-Labs/TabPFN-v2-clf)，请先查阅模型许可。

## 第四阶段 · HGF 跨批次校准与去除对照

[第四阶段报告与复现命令](docs/phase4/README.md) · [分期结果](docs/phase4/metrics.csv) · [配对增益](docs/phase4/paired.csv)

在 CA19-9、CA15-3、CEA 基础上比较加入 HGF 的效果。按批次留出并使用保守血清分界，95% 档同批校准四项比原四项多检出 15/184，99% 档少检出 1/184。该方案需要同批参考对照。详情见报告中的独立阈值分析和回顾性等误报比较。

## 第三阶段 · 限定肿标与跨批次血清验证

[第三阶段报告与复现命令](docs/phase3/README.md) · [韩国独立血清结果](docs/phase3/seoul.csv) · [其他外部队列](docs/phase3/external.csv)

开发集选出 CA19-9、CA15-3、HGF 三项 TabPFN。在韩国队列，锁定的 99% 目标阈值实际特异度为 99.45%，I 期检出 21/89、II 期 29/95。95% 目标实际仅达 71.82%。报告另列批次差异、阈值校准和加入 CEA、β-HCG 的探索结果。

## 第二阶段 · 早期检出与 SHAP 组合筛选

[详细报告与复现命令](docs/phase2/README.md) · [分期检出率与置信区间](docs/phase2/metrics.csv) · [开发集组合对比](docs/phase2/development.csv)

四个模型均在 12 种候选中选出扩展六项（CA19-9、CA15-3、NSE、GDF15、OPN、HGF）。开发集选中的 TabPFN 在 99% 目标下实际特异度为 99.01%（2/203 误报），I 期检出 24/50、II 期 61/125。仅换算法并保留原四项时，同误报数下未观察到改善。结果仅代表该公开队列的内部比较。

![两档特异度目标下的分期结果和 SHAP](docs/phase2/comparison.png)

第二阶段使用独立的 Python 3.11 环境和本地 [TabPFN v2 权重](https://huggingface.co/Prior-Labs/TabPFN-v2-clf)。请先阅读模型许可。

```bash
UV_PROJECT_ENVIRONMENT=.venv-phase2 uv sync --locked --python 3.11 --extra phase2 --extra test
bash run_phase2.sh --download --out artifacts/phase2-study
```

## 第一阶段 · 快速运行

在仓库根目录，使用 Python 3.9–3.12。优先使用锁定环境。

```bash
uv sync --locked --extra test --python 3.11
bash run.sh
.venv/bin/python -m pytest -q
```

也可以用 pip 安装。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[test]'
bash run.sh
```

无参数启动时，若本地缺少数据，将从 [Zenodo 7544181](https://zenodo.org/records/7544181) 下载固定的公开压缩包至 `data/cancerseek.zip`，验证 SHA-256 后在内存中读取。放好压缩包后可断网运行。结果默认输出到 `artifacts/run-日期-时间/`，终端打印最终路径。打开其中的 **report.html** 即可查看每个留出样本的贡献。生成文件和数据均被 Git 忽略。

```bash
# 已有本地压缩包，指定新的输出目录
bash run.sh --archive data/cancerseek.zip --out artifacts/research-01 --seed 1234
# 自定义参数且需自动下载时显式加 --download
bash run.sh --download --out artifacts/research-02
```

也支持虚拟环境内的 `tumorml` 或 `python -m tumorml` 入口。不会覆盖已有运行目录。不要依据留出分数反复更换种子或主模型。

## 第一阶段分析流程

1. 通过血浆样本编号一对一匹配 S4 和 S6，验证临床患者键唯一、癌种和分期一致。仅显式白名单能进入模型。
2. 按分期和对照分层拆分训练、阈值和内部留出集。各方法共用训练集五折，正则化强度在各训练折内部三折选取。
3. 在训练折内对齐检测上下限，比较单指标、年龄性别、正则化 Logistic、样条 Logistic、四项树模型、六项树模型。额外运行检测限编码压力测试。
4. 主模型预先指定为四项梯度提升树。用阈值集对照确定判阳分界，锁定后评估留出表现。报告实际敏感度、特异度、AUROC、AP、配对差值和分组检出数。
5. 用 SHAP TreeExplainer 计算开发集折外与主模型留出集的逐行贡献，验证对数几率与评分的重建误差。报告内含蜂群图、依赖图、瀑布图和分组筛选。

## 数据与引用

- Halner 等，[DEcancer v1.0.0](https://doi.org/10.5281/zenodo.7544181)，CC BY 4.0。使用其中 CancerSEEK 的两张表，重新进行标志物选择、转换、拆分和建模。
- Cohen 等，[Science 2018](https://doi.org/10.1126/science.aar3247)。本项目只研究部分蛋白指标，不复现原文多分析物算法。
- [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)。贡献以模型输出的对数几率计量。
