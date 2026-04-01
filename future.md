# IsoGraph Role C — 需求差距分析与未来优化

## 一、与PPT原始需求的差距

逐项对照PPT Slide 34/37/38/39 中对成员C的具体要求，标注当前实现状态。

### 1. 工程任务1：VE-MDP物理环境响应

#### 1.1 响应 Zoom

| PPT要求 | 当前状态 | 差距 |
|---------|---------|------|
| 接收坐标，使用 `torchvision.transforms` 对原图极速 Crop 和 Resize | 使用 PIL 实现，未使用 torchvision | **次要差距**。PIL 功能等价，但 torchvision 在 GPU 上可与模型推理流水线共享 CUDA 内存，避免 CPU↔GPU 搬运。当图像在 GPU tensor 上时，PIL 需要先搬回 CPU，这在 SDPO 训练循环中会造成不必要的延迟。 |

#### 1.2 响应 Call_SVM（PPT标注"较难"）

| PPT要求 | 当前状态 | 差距 |
|---------|---------|------|
| 内存常驻一个极轻量视觉模型 | `ONNXLayoutSVM` 仅写了接口桩，`extract()` 直接 `raise NotImplementedError` | **关键差距**。当前只有 `DummySVM`（从oracle图模拟），没有真实的模型推理能力。Phase 2 需要真实 SVM 来处理 B 生成的 100K 图像。 |
| 建议 ONNX 格式的 LayoutLMv3 或轻量级 YOLO/RT-DETR | 未实现任何模型加载/推理逻辑 | **关键差距**。需要落地具体的 ONNX 推理流水线。 |
| 毫秒级推理 | 无法评估 | DummySVM 本身是 O(n) 的简单过滤，但真实 SVM 的延迟是未知数。 |
| 输出转化为文本表示返回给 A | `LocalGraph.to_text()` 已实现 JSON 序列化 | **已满足** |

#### 1.3 当前代码中 step_zoom 返回的是纯文字描述

PPT原意是返回裁剪后的**图片patch**给 SVM 做后续推理，但当前 `step_zoom` 返回的是一段字符串。这是因为 A 的 `ActionInterceptor` 设计的接口就是 `feedback: str`。实际工程上，Zoom 的结果应该在环境内部缓存（作为 `I_local(t)`），下一步 `call_svm` 时自动使用最近一次 zoom 的 patch。**当前代码未实现这个内部状态传递**——`step_svm()` 忽略了 zoom 产出的 patch。

### 2. 工程任务2：最优传输图验证

| PPT要求 | 当前状态 | 差距 |
|---------|---------|------|
| 精通 POT 库 | 已集成 `ot.gromov.fused_gromov_wasserstein`，有 Sinkhorn 回退 | **已满足** |
| 使用 `torchvision.ops.box_iou` 计算 IoU | 使用纯 numpy 手写的 `_iou()` | **次要差距**。手写版本功能正确但不支持 GPU batch 计算。当节点数增大到百级时，`torchvision.ops.box_iou` 的向量化优势会显现。 |
| 计算语义成本矩阵 C（IoU + 类别判定） | 已实现 `build_semantic_cost_matrix`，权重 0.7/0.3 | **已满足** |
| 计算邻接矩阵 A | 已实现 `build_adjacency_matrix` | **已满足** |
| 调用 `ot.gromov.fused_gromov_wasserstein` 算出唯一 T* | 已实现 `compute_fgw_transport` | **已满足** |

### 3. 工程任务3：解耦评分与DGR文本翻译

| PPT要求 | 当前状态 | 差距 |
|---------|---------|------|
| S_node, S_edge, S_order 三通道 | 已实现 | **已满足** |
| 包含 Kendall tau 的快速计算 | 使用 `scipy.stats.kendalltau`，有手写回退 | **已满足** |
| 大量 f-string 模板 | 三通道各有模板，但模板种类偏少 | **部分差距**。见下方详细分析 |
| 遍历 T* 找到错位的节点对，拼接成人话 | `_extract_diagnostics` 做了错位检测，DGR 报告中有具体节点 ID | **基本满足**，但粒度不够 |
| 例如 "你错误地把 [节点A] 连到了 [节点B]" | 当前只说 "Missing edge: 'A' --[TYPE]--> 'B'" | **差距**。PPT要求的是更自然的中文人话，指出"你做错了什么"，而非仅列出缺失边 |

### 4. DGR报告模板的具体差距

论文和PPT Slide 23 给出了一个标杆DGR示例：

> [System Diagnostic]: Semantic alignment is perfect (S_node = 1.0), but spatial topology is distorted (S_edge = 0.25). **Structural Error: You incorrectly connected the main text node 'N_001' to all subsequent annotations linearly. The layout dictates a parallel branching topology.** Consequently, the reading order is inverted (Kendall τ = 0.40). Please reconstruct the logical edges based on this spatial feedback.

关键特征：
- 是**一整段连贯的英文**，不是分条目列表
- 明确指出了**错误的连接方式**（linearly）和**正确的拓扑**（parallel branching）
- 通过 T* 回溯到了**具体的节点 ID**（N_001）

当前代码的DGR输出是**结构化的多行列表格式**（`[OK]`/`[!!]` + 分条），虽然信息量足够，但与论文中的**一段流畅叙事**风格有差距。需要增加一个"叙事模式"模板，把三通道批评融合成一段话。

### 5. PPT的首要任务

> "写一个独立的评测脚本：输入一张真实的预测图和一张预言图，必须能立刻弹出一句准确的DGR人话报错"

`eval_standalone.py` 已实现，但接受的是 JSON 文件而非"图片"。PPT说的"预测图"可能指的是：
- (a) 模型产出的预测图（predicted graph JSON）——当前已支持
- (b) 一张渲染出来的古籍图片——当前不支持直接从图片端到端评测（需要先 SVM 提取再 FGW 验证）

如果是 (b)，需要一条完整管线：`图片 → SVM → Gl → FGW(Gl, Gg) → DGR`。当前 SVM 是 Dummy 的，所以这条路走不通。

### 6. Pydantic Schema 与PPT Slide 33 的对照

| PPT要求 | 当前状态 | 差距 |
|---------|---------|------|
| `bbox` 字段（4值） | 使用 `polygon`（8值） | **不一致**。PPT Slide 33 的 JSON 示例用 `"bbox": [800, 100, 850, 400]`（4值），但 A 的 `global_oracle_graph_demo.json` 用 `"polygon"` 8值。当前代码跟随了 A 的格式。需要与 B 确认最终使用哪种格式，或同时兼容。 |
| `hallucination_type` 字段 | 使用 `adversarial_scenario` | **命名不一致**。PPT 用 `hallucination_type`，A 的 demo JSON 用 `adversarial_scenario`。当前代码跟随 A。 |
| 印章 SEAL 节点绝不能有 READS_AFTER 边 | 未在 schema 中校验 | **遗漏**。PPT Slide 32 明确要求这个约束。 |

### 7. 邻接矩阵的构建逻辑

当前 `build_adjacency_matrix` 对所有边类型一视同仁，全部设为 `A[si, ti] = 1.0`。但PPT Slide 32 明确区分了**时序边**（READS_AFTER, INVERTS, REPLACES）和**空间/关系边**（ANNOTATES, DESCRIBES, OVERLAPS）。论文公式中的邻接矩阵 A 应该只编码**拓扑结构边**，而 S_order 只计算 READS_AFTER 链上的顺序。

当前代码的 S_order 计算确实只过滤 READS_AFTER 边来做拓扑排序（正确），但邻接矩阵 A 混入了所有类型的边来计算 S_edge，这可能导致 ANNOTATES 等关系边被当成拓扑边来惩罚，**不完全符合"正交解耦"的设计意图**。

---

## 二、可能的优化方向

### 高优先级（影响 Phase 1 硬阻断里程碑 4.4）

#### P0-1: Zoom → SVM 的内部状态传递

当前 `step_zoom` 和 `step_svm` 是完全独立的。需要在环境内部维护一个 `_last_patch` 成员：

```python
def step_zoom(self, polygon):
    ...
    self._last_patch = crop_and_resize(self.image, polygon)
    self._last_patch_bbox = polygon_to_bbox(polygon)
    ...

def step_svm(self, image_patch=None):
    patch = image_patch or self._last_patch
    bbox = self._last_patch_bbox
    local_graph = self.svm.extract(image_patch=patch, patch_bbox=bbox)
    ...
```

这样 A 侧的 `<zoom>` → `<call_svm>` 两步调用才能形成 VE-MDP 论文中描述的"导航→提取"闭环。

#### P0-2: SEAL 节点不可有 READS_AFTER 边的校验

PPT 反复强调这个约束。需要在 `graph_schema.py` 中增加一条 model_validator：

```python
@model_validator(mode="after")
def validate_seal_no_reads_after(self) -> "OracleGraphSchema":
    seal_ids = {n.node_id for n in self.nodes if n.type == NodeType.SEAL}
    for e in self.edges:
        if e.type == EdgeType.READS_AFTER:
            if e.source in seal_ids or e.target in seal_ids:
                raise ValueError(
                    f"SEAL node must not participate in READS_AFTER edges"
                )
    return self
```

#### P0-3: 邻接矩阵按边类型分组

FGW 的邻接矩阵应该对时序边和空间边分别编码，或至少提供权重区分：

```python
def build_adjacency_matrix(nodes, edges, edge_types=None):
    # edge_types: 如 ["READS_AFTER", "ANNOTATES"] 只编码指定类型
    ...
```

这样 S_edge 可以对不同类型的拓扑失真分别计算权重，与论文"正交解耦"的设计更一致。

### 中优先级（影响 Phase 2 训练效果）

#### P1-1: DGR 报告增加"叙事模式"

当前的结构化列表格式适合调试，但论文中的 DGR 是一段连贯的自然语言。需要增加一个 `narrative_mode` 选项，把三通道批评融合成一段话：

```
Semantic alignment is perfect (S_node=1.0), but spatial topology is severely
distorted (S_edge=0.25). You incorrectly connected main text 'n_main1' to
marginalia 'n_side1' with a READS_AFTER edge, but the oracle expects an
ANNOTATES relationship. The layout requires parallel branching, not linear
chaining. Consequently, reading order is inverted (Kendall τ=0.40).
```

这种格式更接近 MLLM 的训练语料分布，Self-Teacher 从中提取信息的效率更高。

#### P1-2: 用 `torchvision.ops.box_iou` 替换手写 IoU

```python
import torch
from torchvision.ops import box_iou

def build_semantic_cost_matrix_gpu(local_nodes, oracle_nodes, ...):
    l_boxes = torch.tensor([_bbox(n) for n in local_nodes])
    g_boxes = torch.tensor([_bbox(n) for n in oracle_nodes])
    iou_matrix = box_iou(l_boxes, g_boxes)  # GPU batch
    ...
```

当节点数 > 50 时，向量化计算有数量级的加速。

#### P1-3: SVM 真实模型集成路线图

按优先级排序：
1. **YOLOv8/RT-DETR (目标检测)**：最快落地，直接输出 bbox + 类别。导出 ONNX 后推理延迟 < 10ms。适合提取节点。
2. **LayoutLMv3 (文档理解)**：能理解文档结构，输出层级关系。但模型较大 (~125M 参数)，ONNX 推理 ~50ms。适合同时提取节点和边。
3. **混合方案**：YOLO 做节点检测，规则引擎（基于空间位置关系）生成边。这是最务实的路线。

#### P1-4: bbox vs polygon 兼容性

需要同时支持 4 值 `bbox` 和 8 值 `polygon`，并在 Schema 中标记首选格式。建议：
- Schema 定义中用 `polygon` (8值) 作为标准
- 提供 `bbox_to_polygon` 工具函数
- FGW 计算内部统一转成 4 值 bbox

### 低优先级（论文收尾阶段）

#### P2-1: `compute_edge_score` 性能优化

当前 O(n_l^2 * n_g^2) 的四重循环在大图上会很慢。可以用 numpy 的 einsum 全向量化：

```python
def compute_edge_score_vectorized(A_local, A_oracle, T_star, lambda_e=1.0):
    # diff[i,i',j,j'] = |A_l[i,i'] - A_g[j,j']|^2
    diff = (A_local[:, :, None, None] - A_oracle[None, None, :, :]) ** 2
    # weight[i,i',j,j'] = T[i,j] * T[i',j']
    weight = T_star[:, None, :, None] * T_star[None, :, None, :]
    distortion = float(np.sum(diff * weight))
    return math.exp(-lambda_e * distortion)
```

内存消耗是 O(n_l^2 * n_g^2)，当 n < 30 时完全可行。

#### P2-2: 增加 SHR (结构幻觉率) 指标

PPT Slide 34 提到成员 D 需要"SHR 结构幻觉率"这个自研指标。建议在 FGWResult 中增加：

```python
@property
def structural_hallucination_rate(self) -> float:
    """SHR = 1 - composite_score"""
    return 1.0 - self.composite_score
```

#### P2-3: 支持批量评测

当前 `eval_standalone.py` 一次只评测一对图。Phase 3 实验阶段需要批量评测 1000+ 样本并输出汇总统计（平均 S_node/S_edge/S_order、各类幻觉的 SHR 分布等）。

---

## 三、总结

**已完成的核心**：FGW 最优传输验证（POT 库集成）、三通道解耦评分、DGR 报告生成、Pydantic Schema、独立评测脚本、与 A 的 ActionResult 接口对接。22 个测试全部通过。

**最关键的差距**：
1. SVM 真实模型未实现（只有 DummySVM），这是 Phase 2 的硬阻断
2. Zoom 和 SVM 之间缺少内部状态传递（`_last_patch`）
3. DGR 报告格式偏"结构化列表"，与论文中的"自然语言叙事"有差距
4. Schema 缺少 SEAL 节点不可参与 READS_AFTER 的关键校验

**建议优先级**：先修 P0 级别的 3 个问题（确保 4.4 硬阻断里程碑的假数据闭环跑通），再推进 P1 级别的优化（Phase 2 训练效果），P2 留到论文收尾阶段。
