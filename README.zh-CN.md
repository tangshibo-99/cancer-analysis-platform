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
| [hospital.py](src/tumorml/hospital.py) 与 [hospital_audit.py](src/tumorml/hospital_audit.py) | 常规组合开发、来源差异检查 |
| [transfer.py](src/tumorml/transfer.py)、[batch_validation.py](src/tumorml/batch_validation.py) 与 [serum.py](src/tumorml/serum.py) | 公开外部数据、跨批次验证与血清重训 |
| [hgf.py](src/tumorml/hgf.py) 与 [hgf_metrics.py](src/tumorml/hgf_metrics.py) | HGF 批次校准、配对检出差值和区间 |
| [绘图脚本](scripts) | 从汇总表生成各阶段报告插图 |
| [测试](tests) | 数据校验、阈值隔离、解释一致性、外部队列与分批评估 |
