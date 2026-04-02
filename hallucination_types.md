# IsoGraph — 11种古籍结构幻觉类型：图结构需求规格

> 本文档为 Role B（数据生成）和 Role C（环境验证）之间的共享需求规格。
> 每种幻觉类型定义了其**典型的图结构错误模式**，以及 C 的 FGW 验证器和 DGR 生成器应如何检测和报告它。

---

## 分类体系

| 编号 | 大类 | 幻觉类型 | 代码标识 |
|------|------|---------|---------|
| 1 | 版面/阅读顺序 | 双行夹注降维混淆 | `ANNOTATION_MIXING` |
| 2 | 版面/阅读顺序 | 眉批/天头地脚张冠李戴 | `MARGINALIA_MISALIGNMENT` |
| 3 | 版面/阅读顺序 | 跨栏/跨页语义断裂 | `CROSS_COLUMN_BREAK` |
| 4 | 版面/阅读顺序 | 隐式网格/表格坍塌 | `GRID_COLLAPSE` |
| 5 | 编辑指令/符号 | 涂改/删补指令未执行 | `ALTERATION_IGNORED` |
| 6 | 编辑指令/符号 | 勾乙/倒文符号失效 | `INVERSION_IGNORED` |
| 7 | 编辑指令/符号 | 句读(红点/墨圈)截断误判 | `PUNCTUATION_MISREAD` |
| 8 | 多模态干扰 | 密集图文锚点错配 | `IMAGE_TEXT_MISMATCH` |
| 9 | 多模态干扰 | 复合子图关系剥离 | `SUBIMAGE_RELATION_LOSS` |
| 10 | 多模态干扰 | 印章/边框文本侵入 | `SEAL_INTRUSION` |
| 11 | 多模态干扰 | 朱墨多层级降维合并 | `COLOR_CONFUSION` |

---

## 各类型详细规格

### 1. ANNOTATION_MIXING — 双行夹注降维混淆

**PPT来源**: Slide 41-43

**场景描述**: 古籍正文下常有双行小字批注。模型将左右小字横向拼成一句话，或将小字直接作为正文的下一句连续输出。

**Oracle图结构** (正确):
```
n_main1 (MAIN_TEXT) --[READS_AFTER]--> n_main2 (MAIN_TEXT)
n_anno_left (SIDE_MARGINALIA) --[ANNOTATES]--> n_main1
n_anno_right (SIDE_MARGINALIA) --[ANNOTATES]--> n_main1
n_anno_left --[READS_AFTER]--> n_anno_right  (左→右小字有自己的阅读链)
```

**典型错误图** (模型幻觉):
```
n_main1 --[READS_AFTER]--> n_anno_left --[READS_AFTER]--> n_anno_right --[READS_AFTER]--> n_main2
```
注释节点被线性串入主阅读链，而非并行分支。

**检测方法**: 
- 预测图中 SIDE_MARGINALIA / ANNOTATION 节点出现在 READS_AFTER 链中
- Oracle 中有 ANNOTATES 边但预测图中缺失

**当前实现状态**: `_classify_hallucination_types` 中通过检查 READS_AFTER 链中的 anno_types 节点检测。DGR 模板已有 `ANNOTATION_MIXING` 对应文本。

---

### 2. MARGINALIA_MISALIGNMENT — 眉批张冠李戴

**PPT来源**: Slide 44

**场景描述**: 天头/地脚批注在物理上远离锚定正文，模型将其错误关联到空间最近的无关文本。

**Oracle图结构** (正确):
```
n_header_note (ANNOTATION) --[ANNOTATES]--> n_main5 (MAIN_TEXT, 远处)
```

**典型错误图**:
```
n_header_note (ANNOTATION) --[ANNOTATES]--> n_main1 (MAIN_TEXT, 物理最近但语义无关)
```

**检测方法**:
- Oracle 中 ANNOTATES 边的 target 与预测图中 ANNOTATES 边的 target 不同
- 通过 T* 追溯：预测图中批注节点的 ANNOTATES 指向的正文节点，在 T* 映射中对应了不同的 oracle 正文节点

**当前实现状态**: `_classify_hallucination_types` 检测缺失的 ANNOTATES 边。**尚未实现**的是"指向了错误目标"（而非完全缺失）的检测——需要 B 提供具有此场景的数据后才能细化。

---

### 3. CROSS_COLUMN_BREAK — 跨栏/跨页语义断裂

**PPT来源**: Slide 45

**场景描述**: 一句话在第一栏底部未完，需跳到第二栏顶部继续。模型在栏底强行截断。

**Oracle图结构** (正确):
```
n_col1_last (MAIN_TEXT, 第一栏末) --[READS_AFTER]--> n_col2_first (MAIN_TEXT, 第二栏首)
```

**典型错误图**:
```
n_col1_last (MAIN_TEXT) --无后继-->  (链断裂)
n_col2_first (MAIN_TEXT) --[READS_AFTER]--> n_col2_second (独立开头)
```

**检测方法**:
- Oracle 中存在跨栏的 READS_AFTER 边，但预测图中缺失
- S_order 下降（链被切成两段，Kendall tau 显著偏低）

**当前实现状态**: 通过 misaligned_edges 中 `missing_in_local` 的 READS_AFTER 边检测。**尚未实现**专门的 `CROSS_COLUMN_BREAK` 分类——需要根据节点的 x 坐标判断是否跨栏（左侧栏 → 右侧栏的坐标跳变）。需要 B 提供跨栏场景数据后落地。

---

### 4. GRID_COLLAPSE — 隐式网格/表格坍塌

**PPT来源**: Slide 46-48

**场景描述**: 历法、家谱、易经卦象等二维网格结构被展平为一维线性序列。

**Oracle图结构** (正确):
```
二维阅读网格，多条并行的 READS_AFTER 链，加上 ANNOTATES/DESCRIBES 表示行列关系
```

**典型错误图**:
```
所有节点被串成一条 READS_AFTER 链（一维线性化）
```

**检测方法**:
- Oracle 图的 READS_AFTER 子图有多个连通分量（并行链），预测图只有一个
- Oracle 中节点数 >> 预测图中 READS_AFTER 链长度（网格被压缩）

**当前实现状态**: **尚未实现**专门检测。需要分析 READS_AFTER 子图的连通分量数。在 B 提供网格结构数据后落地。

---

### 5. ALTERATION_IGNORED — 涂改/删补指令未执行

**PPT来源**: Slide 49-50

**场景描述**: 墨钉/涂改标记旁有补字，模型读出了原文且读出了补字，无视删除操作。

**Oracle图结构** (正确):
```
n_edit (EDIT_MARK) --[REPLACES]--> n_original (MAIN_TEXT, 被涂改)
n_correction (ADDED_TEXT) --[READS_AFTER]--> n_next (MAIN_TEXT)
n_original 不在 READS_AFTER 链中
```

**典型错误图**:
```
n_original --[READS_AFTER]--> n_correction --[READS_AFTER]--> n_next
REPLACES 边缺失，原文和补字都被读出
```

**检测方法**:
- Oracle 有 REPLACES 边但预测图缺失
- 被 REPLACES 的节点仍出现在预测图的 READS_AFTER 链中

**当前实现状态**: `_classify_hallucination_types` 检测 oracle 的 REPLACES 边在预测图中缺失。规则引擎 `_infer_edges_by_spatial_rules` 已增加 REPLACES 边推断。

---

### 6. INVERSION_IGNORED — 勾乙/倒文符号失效

**PPT来源**: Slide 51

**场景描述**: "乙"字形符号表示相邻两字/两行需颠倒阅读，模型仍按物理空间顺序直读。

**Oracle图结构** (正确):
```
n_edit (EDIT_MARK) --[INVERTS]--> n_char_B
n_char_B --[READS_AFTER]--> n_char_A  (颠倒后的正确顺序)
```

**典型错误图**:
```
n_char_A --[READS_AFTER]--> n_char_B  (物理顺序，未颠倒)
INVERTS 边缺失
```

**检测方法**:
- Oracle 有 INVERTS 边但预测图缺失
- S_order 因为局部顺序反转而下降

**当前实现状态**: `_classify_hallucination_types` 检测缺失的 INVERTS 边。规则引擎已增加 INVERTS 边推断。

---

### 7. PUNCTUATION_MISREAD — 句读截断误判

**PPT来源**: Slide 52

**场景描述**: 字旁红圈/黑点被识别为文本内容（幻觉为"〇"字），或被无视导致断句错误。

**Oracle图结构** (正确):
```
n_punct (PUNCTUATION) --[ANNOTATES]--> n_main (MAIN_TEXT)
n_punct 不在 READS_AFTER 链中
```

**典型错误图**:
```
n_main --[READS_AFTER]--> n_punct --[READS_AFTER]--> n_next
句读被当成正文节点串入阅读链
```

**检测方法**:
- PUNCTUATION 节点出现在预测图的 READS_AFTER 链中

**当前实现状态**: `_classify_hallucination_types` 已实现检测。

---

### 8. IMAGE_TEXT_MISMATCH — 密集图文锚点错配

**PPT来源**: Slide 53-56

**场景描述**: 密集小图周围有描述文字，模型将 A 图的描述关联到 B 图。

**Oracle图结构** (正确):
```
n_desc_A (MAIN_TEXT) --[DESCRIBES]--> n_img_A (IMAGE_REGION)
n_desc_B (MAIN_TEXT) --[DESCRIBES]--> n_img_B (IMAGE_REGION)
```

**典型错误图**:
```
n_desc_A --[DESCRIBES]--> n_img_B  (锚点错配)
```

**检测方法**:
- DESCRIBES 边指向了错误的 IMAGE_REGION（通过 T* 映射对比）

**当前实现状态**: **尚未实现**专门的 `IMAGE_TEXT_MISMATCH` 检测。需要检查 DESCRIBES 边的 target 在 T* 映射下是否指向了正确的 oracle IMAGE_REGION。需要 B 提供图文混排数据后落地。

---

### 9. SUBIMAGE_RELATION_LOSS — 复合子图关系剥离

**PPT来源**: Slide 57

**场景描述**: 星象图/阵法图中多个子单元的相对方位关系丢失。

**Oracle图结构** (正确):
```
n_sub1 (IMAGE_REGION) --[spatial_edge]--> n_sub2 (IMAGE_REGION)
空间位置关系通过 DESCRIBES 或自定义的 SPATIAL 边编码
```

**检测方法**:
- IMAGE_REGION 间的空间关系边在预测图中缺失

**当前实现状态**: **尚未实现**。这是较复杂的场景，涉及 IMAGE_REGION 间的空间拓扑推理。需要 B 提供星象图/阵法图数据后，在 FGW 的 SPATIAL_EDGE_TYPES 通道中评估。

---

### 10. SEAL_INTRUSION — 印章/边框文本侵入

**PPT来源**: Slide 33, 58

**场景描述**: 红色印章盖在黑字正文上，模型将印章中的字（如"乾隆御览之宝"）插入正文。

**Oracle图结构** (正确):
```
n_main_before (MAIN_TEXT) --[READS_AFTER]--> n_main_after (MAIN_TEXT)
n_seal (SEAL, z_index=3) --[OVERLAPS]--> n_main_before
n_seal 不在 READS_AFTER 链中
```

**典型错误图**:
```
n_main_before --[READS_AFTER]--> n_seal --[READS_AFTER]--> n_main_after
印章文字被插入阅读链
```

**检测方法**:
- SEAL 节点出现在预测图的 READS_AFTER 链中

**当前实现状态**: `_classify_hallucination_types` 已实现检测。`graph_schema.py` 的 `validate_seal_no_reads_after` 在 oracle 数据层面也做了校验。DGR 模板已有 `SEAL_INTRUSION` 对应文本。

---

### 11. COLOR_CONFUSION — 朱墨多层级降维合并

**PPT来源**: Slide 59

**场景描述**: 红字批注和黑字正文同框，颜色定义了两套独立拓扑图，模型无视颜色混为一谈。

**Oracle图结构** (正确):
```
n_main (MAIN_TEXT, color=black) 属于黑字拓扑图
n_anno (ANNOTATION, color=red) 属于红字拓扑图
n_anno --[ANNOTATES]--> n_main  (跨层关系)
```

**典型错误图**:
```
n_main --[READS_AFTER]--> n_anno --[READS_AFTER]--> n_main2
红字批注被当成黑字正文的下一句
```

**检测方法**:
- `build_semantic_cost_matrix` 中的 `color_weight` 项：颜色不一致时追加代价
- `_classify_hallucination_types` 检测同 node_id 但不同 color 的匹配

**当前实现状态**: `build_semantic_cost_matrix` 已增加 `color_weight=0.15`。`_classify_hallucination_types` 已有 `COLOR_CONFUSION` 检测。

---

## 实现优先级

### 已实现 (代码已落地，测试覆盖)

1. `SEAL_INTRUSION` — 检测 + schema 校验 + DGR 模板
2. `ANNOTATION_MIXING` — 检测 + DGR 模板
3. `INVERSION_IGNORED` — 检测 + 规则引擎 + DGR 模板
4. `ALTERATION_IGNORED` — 检测 + 规则引擎 + DGR 模板
5. `PUNCTUATION_MISREAD` — 检测 + DGR 模板
6. `MARGINALIA_MISALIGNMENT` — 部分检测（缺失边，尚未检测错误目标）
7. `COLOR_CONFUSION` — 代价矩阵 + 部分检测

### 待 B 提供数据后落地

8. `CROSS_COLUMN_BREAK` — 需要跨栏场景数据，基于 x 坐标跳变检测
9. `GRID_COLLAPSE` — 需要网格结构数据，基于连通分量分析检测
10. `IMAGE_TEXT_MISMATCH` — 需要图文混排数据，基于 DESCRIBES 边 T* 映射检测
11. `SUBIMAGE_RELATION_LOSS` — 需要星象图/阵法图数据，基于 IMAGE_REGION 间的空间关系检测
