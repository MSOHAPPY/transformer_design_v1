# 三相油浸式配电变压器电磁设计引擎（Python 重构版 V1.0）

本项目将原 `三相油浸变压器优化设计V83.xls`（`Sheet3` + `表1`）及外部 Access 数据库 `SRSJ.mdb` 完整解耦重构为模块化、无状态、强类型的 Python 工程计算包，彻底摆脱 Excel/VBA 与 Jet `.mdb` 依赖，面向跨机型扩展与第二阶段 **NSGA-II 多目标帕累托优化** 设计。

## 目录结构

```text
transformer_design/
├── data/                         # 工程基础库（零驱动 CSV/JSON，Git 可审）
│   ├── mdb_archive/              # SRSJ.mdb 全部 15 张表完整归档 CSV
│   ├── tables/                   # 清洗后的圆/扁线表、圆/长圆铁心片型表、原始与修正版分级绝缘表
│   ├── materials/                # 硅钢片拟合曲线与导体物性 JSON
│   └── standards/                # GB S9/S11/S13 标准性能库 JSON
├── domain/                       # 强类型不可变输入/中间状态/输出模型 (dataclass)
├── physics/                      # 策略插件化电磁计算内核 (Protocol)
│   ├── electrical.py             # Stage 1: 铭牌电气与分接折算
│   ├── core/                     # Stage 2/3/5/6a: 叠片铁心截面/窗框、铁损与激磁
│   ├── winding/                  # Stage 4: 同心层式/箔式绕组几何、绝缘与电阻
│   ├── impedance/                # Stage 6b/c: 负载损耗、V83 阻抗插件 & 精确梯形安匝积分插件
│   ├── thermal/                  # Stage 7: 绕组对油温升 & 波纹油箱热-流-力闭环
│   └── cost.py                   # Stage 8: 主材与整机成本
├── assembly/                     # 8 阶段无环 DAG 流水线评估器 & 预设工厂
├── optim/                        # NSGA-II 混合变量编解码器 (DesignCodec) & 分层网格寻优器
├── cli.py                        # 命令行结构化 JSON 评测入口
└── tests/                        # 黄金回归、缺陷修复与全分支自动化测试集
```

## 快速上手

```python
from transformer_design import (
    FidelityMode,
    ImpedanceModelType,
    create_oil_distribution_evaluator,
    build_s13_1000_benchmark,
)

evaluator = create_oil_distribution_evaluator()
spec, variables, config = build_s13_1000_benchmark(
    fidelity=FidelityMode.ACCURATE,
    impedance_model=ImpedanceModelType.LEGACY_V83,
)
result = evaluator.evaluate(spec, variables, config)
print(result.to_json())
```

### 运行全部自动化测试

```bash
python -m unittest discover -s transformer_design/tests -v
```

### 命令行评估

```bash
python -m transformer_design.cli --fidelity accurate --impedance legacy_v83 --output result.json
```
