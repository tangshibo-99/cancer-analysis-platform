# TumorML · Python 模块导航

先读[快速运行](README.md)，再看[研究设计、字段和重载示例](docs/Python分析说明.md)。

| 模块 | 职责 |
|---|---|
| [data.py](src/tumorml/data.py) | 公开包校验、表关联、字段检查、星号与单位解析 |
| [models.py](src/tumorml/models.py) | 模型白名单、折内检测限、模型管道、正则参数搜索 |
| [study.py](src/tumorml/study.py) | 患者互斥拆分、折外预测、冻结阈值与留出评估 |
| [evaluate.py](src/tumorml/evaluate.py) | 特异度阈值、混淆矩阵、分组区间和配对差值 |
| [explain.py](src/tumorml/explain.py) | 逐例 TreeSHAP、加和检查与名次范围 |
| [report.py](src/tumorml/report.py) 与 [viewer.py](src/tumorml/viewer.py) | 离线图表与逐例贡献浏览 |
| [early.py](src/tumorml/early.py) 与 [early_models.py](src/tumorml/early_models.py) | 四模型开发、折内 SHAP 选项、锁定和留出解释 |
| [early_metrics.py](src/tumorml/early_metrics.py) 与 [ablation.py](src/tumorml/ablation.py) | [两档特异度的分期比较与去除单项实验](docs/phase2/README.md) |
| [第二阶段测试](tests/test_early.py) | 独立阈值、组合选择、Shapley 加和与交互 |
| [测试](tests/test_tumorml.py) | 数据错误、隔离、阈值、模型重载、解释一致性和完整公开数据流程 |

历史 R 界面只供对照，不与新分析共享模型、状态或阈值。
