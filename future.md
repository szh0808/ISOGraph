# IsoGraph Role C — 需求差距分析与未来优化 (v2)

> 基于对PPT全部59页幻灯片的逐页通读，与当前代码实现的逐项对照。

---

## 一、已修复的差距（v1 中识别，已落地）

| 编号 | 问题 | 修复情况 |
|------|------|---------|
| P0-1 | Zoom→SVM 内部状态断裂 | `step_zoom` 缓存 `_last_patch` / `_last_patch_bbox`，`step_svm` 自动消费 |
| P0-2 | SEAL 节点可参与 READS_AFTER | `graph_schema.py` 新增 `validate_seal_no_reads_after` |
| P0-3 | 邻接矩阵混入所有边类型 | `build_adjacency_matrix` 按 `TEMPORAL_EDGE_TYPES` 过滤 |
| P1-1 | DGR 只有列表格式 | 新增 `narrative_mode` 叙事模式 |
| P1-2 | 手写 IoU | 优先使用 `torchvision.ops.box_iou`，自动回退 |
| P1-3 | ONNXLayoutSVM 空壳 | 完整实现 ONNX 推理 + `_infer_edges_by_spatial_rules` 规则引擎 |
| P1-4 | bbox/polygon 不兼容 | `NodeSchema` 同时接受两种格式，自动互转 |
| P2-1 | edge_score O(n^4) 循环 | n<=50 时全向量化 4D 广播 |
| P2-2 | 缺少 SHR 指标 | `FGWResult.structural_hallucination_rate` |
| P2-3 | 只能单样本评测 | `--batch_dir` 批量模式 + 汇总统计 |

---

## 二、仍然存在的差距

### 2.1 S_order 未排除非阅读链节点（SEAL/PUNCTUATION/IMAGE_REGION）

**PPT Slide 32-33**反复强调：SEAL 节点"绝不能有 READS_AFTER 边"，在时序图上必须跳过。

**当前问题**：`compute_order_score` 中 `_topo_order` 用拓扑排序提取 READS_AFTER 链（正确），但第 307-310 行把**不在链中的节点**追加到排序末尾：

```python
for n in nodes:
    nid = n.get("node_id", "")
    if nid not in order:
        order.append(nid)  # SEAL 节点被追加到这里
```

SEAL、PUNCTUATION、IMAGE_REGION 等节点不参与逻辑阅读，但被追加到排序尾部后参与了 Kendall tau 计算，人为拉低了 S_order 的准确性。

**应修复为**：仅对参与 READS_AFTER 链的节点计算 S_order，显式排除非时序节点。

### 2.2 DGR 缺少11种幻觉类型的针对性模板

**PPT Slide 33**给出了一个标杆示例：

> "你把视觉上遮挡的印章当成了时序正文。"

**PPT Slide 41-59**详细定义了11种幻觉场景，每种都有独特的拓扑错误模式：

| 类别 | 幻觉类型 | 典型的图结构错误特征 |
|------|---------|-------------------|
| 版面 | 双行夹注降维混淆 | SIDE_MARGINALIA 被线性串入 READS_AFTER 链而非并行分支 |
| 版面 | 眉批张冠李戴 | ANNOTATION 的 ANNOTATES 边指向了空间最近而非语义正确的正文 |
| 版面 | 跨栏语义断裂 | 跨栏的 READS_AFTER 链被截断，两栏变成独立子图 |
| 版面 | 隐式网格坍塌 | 二维网格结构被展平为一维 READS_AFTER 链 |
| 编辑 | 涂改指令未执行 | REPLACES 边缺失，被涂改的节点和补字节点同时存在于 READS_AFTER 链 |
| 编辑 | 勾乙符号失效 | INVERTS 边缺失，颠倒区域按物理顺序直读 |
| 编辑 | 句读截断误判 | PUNCTUATION 节点被错误串入 READS_AFTER 链 |
| 多模态 | 图文锚点错配 | DESCRIBES 边指向了错误的 IMAGE_REGION |
| 多模态 | 子图关系剥离 | 缺少 IMAGE_REGION 间的空间关系边 |
| 多模态 | 印章文本侵入 | SEAL 节点出现在 READS_AFTER 链中 |
| 多模态 | 朱墨降维合并 | 不同 `color` 属性的节点被错误合并 |

当前 DGR 只有三个通道（node/edge/order）的通用模板。**应增加一个幻觉类型检测层**：基于 T* 和 misaligned_edges 的模式，自动识别属于哪一种幻觉，然后输出**针对性的自然语言批评**。

例如，检测到 SEAL 节点出现在预测图的 READS_AFTER 链中时，DGR 应输出：

> "You incorrectly inserted the seal entity 'n_seal1' into the reading chain. Seals are visual overlays (z_index=3) and must be skipped in the logical reading order."

而不仅仅是通用的 "Missing edge" / "Spurious edge"。

### 2.3 颜色模态未纳入代价矩阵

**PPT Slide 30** 强调统一色板（朱红 RGB(200,50,50)、墨黑），**Slide 59** 指出"朱墨多层级降维合并"是一种独立的幻觉类型——颜色本身定义了两套独立的拓扑图。

当前 `build_semantic_cost_matrix` 只考虑 IoU + type_mismatch。如果一个红字批注节点 (color="red") 被匹配到黑字正文节点 (color="black")，语义代价中没有颜色惩罚。

**应增加**：`color_weight` 项，当节点属性中 `color` 不一致时追加代价。

### 2.4 VE-MDP 状态三元组不完整

**PPT Slide 4-7** 定义 VE-MDP 状态为 `s_t = ⟨I_global, I_local(t), H_<t⟩`：
- `I_global`：全局下采样的宏观拓扑锚点，贯穿整个 episode
- `I_local(t)`：当前 zoom 的局部高分辨率 patch
- `H_<t`：历史轨迹 (a₀, e₀, ..., a_{t-1}, e_{t-1})

当前环境只维护了 `_last_patch`（≈ I_local）和 `_accumulated_local`（≈ 部分 H_<t）。**缺少 `I_global` 的显式维护**。当 SVM 需要判断一个 patch 在全局哪个栏/列时，没有全局上下文会导致空间关系推断不准。

### 2.5 规则引擎未处理 INVERTS 和 REPLACES 边

`_infer_edges_by_spatial_rules` 函数生成了 READS_AFTER / ANNOTATES / OVERLAPS 三种边，但没有处理：
- **INVERTS**：检测到勾乙符号 (EDIT_MARK) 时应生成指向被颠倒节点的边
- **REPLACES**：检测到涂改墨钉 (EDIT_MARK) 覆盖正文时应生成替换边

这两种边对于幻觉类型 5（涂改指令未执行）和 6（勾乙符号失效）的检测至关重要。

### 2.6 Pydantic Schema 缺少自适应切分验证

**PPT Slide 31** "中断切分原则"：当一个语义块被印章遮挡时，必须在中断处强制切分为两个节点。

当前 schema 没有验证这个约束。理论上如果一个 MAIN_TEXT 节点的 bbox 完全包含了一个 SEAL 节点的 bbox，说明正文没有在印章处断开——这是数据生成错误。

### 2.7 FGW 中 SPATIAL_EDGE_TYPES 的结构差异未被独立评估

当前 `FGWVerifier.verify()` 只用 `TEMPORAL_EDGE_TYPES` 构建邻接矩阵。**ANNOTATES / DESCRIBES / OVERLAPS** 等空间关系边的结构差异完全没有参与 S_edge 评分。

PPT 的设计意图是"正交解耦"——时序和空间是两个独立的通道。但当前实现只评估了时序通道，空间关系的正确性被忽略了。

**建议**：增加 `S_edge_spatial` 第四通道，用 `SPATIAL_EDGE_TYPES` 构建第二组邻接矩阵，独立计算空间关系的 GW 失真。

---

## 三、优化建议（按优先级排列）

### 紧急 — Phase 1 里程碑 (4.4)

**F1: 修复 S_order 中的非阅读链节点污染**

```python
NON_READING_TYPES = {"SEAL", "PUNCTUATION", "IMAGE_REGION", "EDIT_MARK"}

def _topo_order(nodes, edges):
    reading_nodes = [n for n in nodes
                     if n.get("type") not in NON_READING_TYPES]
    # ... 只对 reading_nodes 做拓扑排序 ...
```

这个修复直接影响 S_order 的准确性，是 Phase 1 闭环验证的前提。

**F2: 增加"印章侵入"的专项 DGR 检测**

PPT Slide 33 给出的标杆 DGR 报错就是这个场景。在 `_extract_diagnostics` 中增加：

```python
# 检测：预测图中 SEAL 节点是否被插入了 READS_AFTER 链
seal_ids = {n.get("node_id") for n in local_nodes if n.get("type") == "SEAL"}
for e in local_edges:
    if e.get("type") == "READS_AFTER":
        if e.get("source") in seal_ids or e.get("target") in seal_ids:
            misaligned.append({
                "status": "seal_in_reading_chain",
                "seal_node": ...,
                "detail": "Seal inserted into READS_AFTER chain"
            })
```

DGR 模板中增加：

```
"You incorrectly inserted seal '{seal_id}' into the logical reading chain.
 Seals are z_index=3 visual overlays and must be skipped in the reading order."
```

### 重要 — Phase 2 训练效果

**F3: 代价矩阵增加颜色通道**

```python
def build_semantic_cost_matrix(local_nodes, oracle_nodes,
                                iou_weight=0.6, type_weight=0.25,
                                color_weight=0.15):
    ...
    color_mismatch = 0.0 if l_color == g_color else 1.0
    C[i,j] = (1-iou)*iou_weight + type_mm*type_weight + color_mm*color_weight
```

**F4: S_edge_spatial 第四通道**

```python
A_l_spatial = build_adjacency_matrix(local_nodes, local_edges,
                                      edge_types=SPATIAL_EDGE_TYPES)
A_g_spatial = build_adjacency_matrix(oracle_nodes, oracle_edges,
                                      edge_types=SPATIAL_EDGE_TYPES)
S_edge_spatial = compute_edge_score(A_l_spatial, A_g_spatial, T_star)
```

并在 DGR 中增加空间关系通道的独立批评。

**F5: 11种幻觉类型的模式检测器**

在 `_extract_diagnostics` 之后增加一个 `_classify_hallucination_type` 方法，基于 misaligned_edges 的模式自动判断属于哪一类幻觉：

```python
def _classify_hallucination_type(self, misaligned, local_nodes, local_edges):
    # SEAL in reading chain → "SEAL_INTRUSION"
    # SIDE_MARGINALIA with READS_AFTER instead of parallel → "ANNOTATION_MIXING"
    # READS_AFTER chain broken at column boundary → "CROSS_COLUMN_BREAK"
    # EDIT_MARK without INVERTS edge → "INVERSION_MARK_IGNORED"
    # ...
    return hallucination_type
```

DGR 中根据分类结果选择针对性模板。

**F6: 规则引擎增加 INVERTS/REPLACES 边推断**

在 `_infer_edges_by_spatial_rules` 中增加：
- 检测到相邻的 EDIT_MARK（勾乙符号形态）→ 生成 INVERTS 边指向其后方的正文节点
- 检测到 EDIT_MARK 覆盖正文（OVERLAPS + 补字在旁）→ 生成 REPLACES 边

### 锦上添花 — Phase 3/4 论文阶段

**F7: VE-MDP 完整状态三元组**

在 `IsoGraphEnvironment.__init__` 中增加 `self._i_global` 维护全局视图，SVM 推理时可以参考全局上下文来判断 patch 所在的栏位。

**F8: 自适应切分验证**

在 schema 中增加验证：如果一个 MAIN_TEXT 节点的 bbox 与 SEAL 节点的 bbox 有显著重叠（IoU > 0.3），则应该被切分成两个节点。

**F9: 按幻觉类型的 SHR 分布统计**

在批量评测中增加按 `adversarial_scenario` 分组的统计，输出每种幻觉类型的平均 SHR，用于论文 Table 2 消融实验。

---

## 四、当前实现状态总结

### 已实现（30个测试通过）

- FGW 最优传输验证（POT + Sinkhorn 回退）
- 三通道正交评分（S_node / S_edge / S_order）
- DGR 诊断报告（结构化 + 叙事两种模式）
- Pydantic Schema（bbox+polygon 兼容，SEAL 校验，z-index 校验）
- VE-MDP 环境（Zoom patch 缓存 → SVM → 证据累积 → DGR）
- SVM 封装（DummySVM + ONNX 推理 + 空间规则引擎）
- 独立评测脚本（单样本 + 批量）
- SHR 结构幻觉率指标
- 与 A 的 ActionResult 接口完全兼容

### 核心差距（按影响排序）

1. **S_order 被非阅读链节点污染** — 直接影响评分准确性（F1）
2. **DGR 缺少11种幻觉类型的针对性模板** — PPT 反复强调的"人话报错"要求（F2/F5）
3. **颜色模态未参与代价矩阵** — 导致朱墨混淆类幻觉检测不到（F3）
4. **SPATIAL_EDGE_TYPES 结构差异未评估** — ANNOTATES/OVERLAPS 的错误被忽略（F4）
5. **规则引擎缺少 INVERTS/REPLACES** — 编辑指令类幻觉检测不到（F6）
