# IsoGraph Role C - 环境仲裁与结构验证模块

> NeurIPS 2026 · IsoGraph: Self-Distillation Policy Optimization with Rich Feedback for MLLM Structural Hallucinations

## 概述

本模块实现 IsoGraph 论文 Section 3.1-3.3 的核心功能，作为 MLLM 与物理世界交互的桥梁，以及最严厉的"阅卷老师"。

| 论文章节 | 模块文件 | 功能 |
|----------|---------|------|
| 3.1 VE-MDP | `image_utils.py`, `svm_wrapper.py` | 图像裁剪 (Zoom) 与符号图提取 (Call_SVM) |
| 3.2 Decomposed Verification | `fgw_verification.py` | 基于 FGW 最优传输的分解结构验证 |
| 3.3 DGR | `dgr_generator.py` | 诊断图报告生成 (Diagnostic Graph Report) |
| 数据校验 | `graph_schema.py` | Pydantic JSON Schema (与 Role B 共享) |
| 主环境 | `isograph_env_c.py` | 整合所有子模块，对接 Role A 的 ActionInterceptor |
| 评测 | `eval_standalone.py` | 独立评测脚本 |

## 安装

```bash
pip install -r C/requirements.txt
```

核心依赖:
- `numpy` >= 1.24
- `scipy` >= 1.10 (Kendall tau)
- `POT` >= 0.9 (Fused Gromov-Wasserstein)
- `pydantic` >= 2.0 (JSON Schema 校验)
- `Pillow` >= 9.0 (图像处理)

可选: `onnxruntime-gpu` (生产级 SVM 推理)

## 与 Role A 的接口

### 接口协议

A 的 `ActionInterceptor` 在 MLLM 自回归生成遇到 `<zoom>` 或 `<call_svm>` 特殊 token 时挂起生成，调用 `env.step(action_str)`，将返回的 feedback 拼回 Context 窗口后继续生成。

```
ActionInterceptor  ──step(action_str)──>  IsoGraphEnvironment
                   <──ActionResult────────┘
                       .action_type: ActionType (ZOOM / CALL_SVM / UNKNOWN)
                       .action_params: dict
                       .feedback: str   ← 拼回 Context 的文本
```

### 替换 DummyEnvironment

在 A 的代码中，将 `DummyEnvironment` 替换为 `IsoGraphEnvironment`:

```python
# 之前 (A 的 isograph_env.py)
from verl.workers.rollout.isograph_env import DummyEnvironment
env = DummyEnvironment(oracle_graph_path="...")

# 之后 (使用 C 的实现)
from C import IsoGraphEnvironment
env = IsoGraphEnvironment(
    oracle_graph_path="path/to/oracle.json",
    image_path="path/to/image.png",      # 可选
    svm_backend="dummy",                  # "dummy" 或 "onnx"
)
```

`IsoGraphEnvironment` 完全兼容 A 的接口签名:
- `step(action: str) -> ActionResult`
- `step_zoom(polygon: List[float]) -> str`
- `step_svm(image_patch=None) -> str`
- `get_dgr_feedback(trajectory=None) -> str`
- `reset()`

### DGR 反馈格式

DGR 报告文本遵循 A 的 `isograph_sdpo.yaml` 中的 `feedback_template` 格式:

```
[System Diagnostic Report]:
Image: hongloumeng_jiaxu_001 | Scenario: NOTE_MISANCHORING
Scores: S_node=0.850, S_edge=0.350, S_order=0.400

[OK] Semantic Entities: Alignment is strong (S_node=0.850 >= 0.8).
[!!] Spatial Topology Issue (S_edge=0.350 < tau_e=0.7):
  Missing edge: 'n_side1' --[ANNOTATES]--> 'n_main2'. ...
[!!] Sequential Logic Issue (S_order=0.400 < tau_o=0.6):
  Order inversion: 'n_main2' and 'n_side1' appear in wrong order. ...

Please revise: spatial topology, reading order.
Use <zoom> to isolate dense regions and <call_svm> to extract precise graphs.

[Transport Plan Summary]:
  n_main1 -> n_main1 (cost=0.00, good)
  n_main2 -> n_main2 (cost=0.00, good)
  n_side1 -> n_side1 (cost=0.05, good)
```

## 与 Role B 的接口

通过 `graph_schema.py` 中的 Pydantic Schema 共享数据格式:

```python
from C.graph_schema import ImageDataSchema, load_oracle_graph

# 验证 B 生成的 JSON
data = load_oracle_graph("path/to/oracle.json")
print(data.image_id)
print(len(data.oracle_graph.nodes))
```

### Oracle Graph JSON 格式

```json
{
  "image_id": "hongloumeng_jiaxu_001",
  "adversarial_scenario": "NOTE_MISANCHORING",
  "metadata": {"width": 1000, "height": 1000},
  "oracle_graph": {
    "nodes": [
      {
        "node_id": "n_main1",
        "polygon": [850,100, 950,100, 950,500, 850,500],
        "text": "話說周瑞家的送了劉姥姥去後",
        "type": "MAIN_TEXT",
        "attributes": {"group_id": "G_main1", "z_index": 1, "color": "black"}
      }
    ],
    "edges": [
      {"source": "n_main1", "target": "n_main2", "type": "READS_AFTER"}
    ]
  }
}
```

### 节点类型枚举

| NodeType | 说明 | z_index 最小值 |
|----------|------|---------------|
| MAIN_TEXT | 正文 | 无限制 |
| ANNOTATION | 批注/眉批/夹头 | >= 2 |
| SIDE_MARGINALIA | 旁批 | >= 2 |
| ADDED_TEXT | 增补文字 | 无限制 |
| EDIT_MARK | 涂改/删改/墨钉 | >= 2 |
| PUNCTUATION | 句读圈点 | >= 2 |
| IMAGE_REGION | 插图/水墨画 | 无限制 |
| SEAL | 印章 | >= 3 |
| HEADER | 书眉/篇首 | 无限制 |
| INTERLINEAR | 行间小注 | >= 2 |

### 边类型枚举

| EdgeType | 语义 |
|----------|------|
| READS_AFTER | 逻辑阅读顺序 (时间线) |
| ANNOTATES | 批注指向其锚定的正文 |
| OVERLAPS | 印章/墨迹在空间上覆盖文字 |
| INVERTS | 勾乙符号指示顺序颠倒 |
| REPLACES | 删改符号替换原文 |
| DESCRIBES | 文字描述图像区域 (图文锚定) |

### 校验规则

- 印章 (SEAL) 的 `z_index` 必须 >= 3
- 勾乙符号 (EDIT_MARK) 的 INVERTS 边只能从 EDIT_MARK 节点发出
- 所有坐标在 [0, 1000] 范围内
- 边的 source 和 target 必须引用已有节点

## 独立评测脚本

PPT 首要任务: "输入一张预测图和一张预言图，立刻弹出准确的 DGR 人话报错"。

```bash
# Demo 模式 (使用 A/SDPO/ 中的示例 oracle graph)
python -m C.eval_standalone --demo

# 正式评测
python -m C.eval_standalone \
    --predicted path/to/predicted_graph.json \
    --oracle    path/to/oracle_graph.json \
    --alpha 0.5 \
    --tau_node 0.8 \
    --tau_edge 0.7 \
    --tau_order 0.6
```

## 运行测试

```bash
# 全部测试
python -m C.tests.test_fgw
python -m C.tests.test_dgr
python -m C.tests.test_integration
```

## 架构数据流

```
              ┌─────────────────────────────────────────────────────┐
              │  Role A — SDPO Trainer                              │
              │  ┌─────────────────┐   ┌───────────────────────┐    │
              │  │ ActionInterceptor│──>│ IsoGraphRollout       │    │
              │  └────────┬────────┘   └───────────────────────┘    │
              └───────────┼─────────────────────────────────────────┘
                          │ step(action_str)
                          ▼
              ┌─────────────────────────────────────────────────────┐
              │  Role C — IsoGraphEnvironment                       │
              │  ┌──────────┐  ┌───────────┐  ┌──────────────────┐ │
              │  │image_utils│  │SVMWrapper  │  │ FGWVerifier      │ │
              │  │ (Zoom)   │  │(Call_SVM)  │  │ (POT library)    │ │
              │  └──────────┘  └─────┬─────┘  └────────┬─────────┘ │
              │                      │ Gl              │ T*,scores  │
              │                      ▼                 ▼            │
              │                ┌──────────────────────────────┐     │
              │                │     DGRGenerator              │     │
              │                │  f_DGR natural-language text  │     │
              │                └──────────────┬───────────────┘     │
              └───────────────────────────────┼─────────────────────┘
                                              │ ActionResult.feedback
                                              ▼
                                    拼回 MLLM Context 窗口
```

```
              ┌─────────────────────────────────────────────────────┐
              │  Role B — Data Rendering Engine                     │
              │  ┌────────────────┐  ┌──────────────────────┐      │
              │  │ 11 Generators  │──│ Oracle Graph JSON     │──────┤
              │  └────────────────┘  └──────────────────────┘      │
              └─────────────────────────────────┬───────────────────┘
                                                │ Pydantic Schema
                                                ▼
                                       graph_schema.py
                                    (ImageDataSchema 校验)
```

## 核心算法细节

### FGW 最优传输 (Section 3.2)

求解:

$$T^* = \arg\min_{T \in \Pi(\mu_l, \mu_g)} (1-\alpha)\sum_{i,j} C_{ij} T_{ij} + \alpha \sum_{i,j,i',j'} |A^l_{ii'} - A^g_{jj'}|^2 T_{ij} T_{i'j'}$$

实现使用 POT 库的 `ot.gromov.fused_gromov_wasserstein`，无 POT 时回退到基于 Sinkhorn 的近似。

### 三通道评分

| 评分 | 公式 | 含义 |
|------|------|------|
| S_node | exp(-lambda_n * sum(C_ij * T*_ij)) | 节点语义对齐 |
| S_edge | exp(-lambda_e * GW_distortion) | 边拓扑一致性 |
| S_order | max(0, Kendall_tau) | 阅读顺序一致性 |

### DGR 模板触发条件

| 条件 | 触发的批评 |
|------|-----------|
| S_node < tau_n (0.8) | 语义实体批评: 列出幻觉/缺失节点 |
| S_edge < tau_e (0.7) | 空间拓扑批评: 指出错误/缺失的边 |
| S_order < tau_o (0.6) | 序列逻辑批评: 高亮阅读顺序反转 |

## 文件清单

```
C/
├── __init__.py           # 包入口，导出公共 API
├── requirements.txt      # Python 依赖
├── README.md             # 本文件
├── graph_schema.py       # Pydantic 数据校验 (与 B 共享)
├── image_utils.py        # 图像裁剪/Resize 工具
├── svm_wrapper.py        # SVM 封装 (DummySVM + ONNX 预留)
├── fgw_verification.py   # FGW 最优传输验证核心
├── dgr_generator.py      # DGR 诊断报告生成器
├── isograph_env_c.py     # 主环境类 (对接 A 的 ActionInterceptor)
├── eval_standalone.py    # 独立评测脚本
└── tests/
    ├── __init__.py
    ├── test_fgw.py       # FGW 模块单元测试
    ├── test_dgr.py       # DGR 模块单元测试
    └── test_integration.py  # 端到端集成测试
```
