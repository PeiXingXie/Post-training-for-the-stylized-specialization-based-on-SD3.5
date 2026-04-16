# Hard Coding 规则总结文档

本文档汇总两部分 hard coding 设计：

1. **Semantic Slot Reward**
2. **Pointillism Style Reward + Artifact Penalty**

目标是把 VLM 输出的 **checklist JSON** 稳定映射为可计算的标量 reward / penalty，便于训练、评测和 ablation。

---

# 1. 总体原则

## 1.1 输入来源

hard coding 的输入不是原始图像，而是 **VLM 的结构化判断结果**，即两类 JSON：

- **Slot Check JSON**
- **Style + Artifact Check JSON**

---

## 1.2 设计目标

hard coding 需要满足：

- **确定性**：同样输入一定得到同样输出
- **低复杂度**：方便调试和复现
- **可解释**：每个分数能追溯到具体 checklist item
- **可扩展**：后续可增加新项或改权重
- **鲁棒**：即使个别 item 判断有噪声，也不至于整体失真

---

## 1.3 不参与 hard coding 的字段

以下字段**只用于可解释性**，不直接参与打分：

- `evidence`

即：

- `status` / `severity` 用于计算
- `evidence` 仅用于日志、审查、错误分析

---

# 2. Semantic Slot Reward

---

## 2.1 输出结构

VLM 返回的 slot 检查格式如下：

```json
{
  "objects": [
    {"slot": "...", "status": "present|weak|absent", "evidence": "..."}
  ],
  "attributes": [
    {"slot": "...", "status": "present|weak|absent", "evidence": "..."}
  ],
  "counts": [
    {"slot": "...", "status": "present|weak|absent", "evidence": "..."}
  ],
  "relations": [
    {"slot": "...", "status": "present|weak|absent", "evidence": "..."}
  ],
  "scene_background": [
    {"slot": "...", "status": "present|weak|absent", "evidence": "..."}
  ]
}
```

每个 item **独立判断**，不能按类别整体判断。

---

## 2.2 状态到数值的映射

定义：

```python
SLOT_MAP = {
    "present": 1.0,
    "weak": 0.5,
    "absent": 0.0
}
```

含义：

- `present`：清楚满足该 slot
- `weak`：部分满足、模糊满足、可辨认但不完整
- `absent`：缺失或明显不符

---

## 2.3 类别内聚合

对于某个类别，比如 `objects`，设有 \(n\) 个 item，其状态分数分别为：

\[
s_1, s_2, ..., s_n
\]

则该类别分数定义为简单平均：

\[
Score_{cat} = \frac{1}{n}\sum_{i=1}^{n} s_i
\]

如果该类别为空，则建议：

- **不参与加权**
- 即按有效类别重新归一化权重

---

## 2.4 类别权重

推荐默认权重如下：

```python
CATEGORY_WEIGHTS = {
    "objects": 0.30,
    "attributes": 0.20,
    "counts": 0.15,
    "relations": 0.20,
    "scene_background": 0.15
}
```

设计考虑：

- `objects` 最核心，权重最高
- `attributes` 和 `relations` 次重要
- `counts` 往往难但重要性略低
- `scene_background` 有帮助，但通常次于主语义

---

## 2.5 总 Slot Reward

设有效类别集合为 \(C\)，类别权重为 \(w_c\)，类别分数为 \(Score_c\)。

若某些类别为空，则只对有效类别重归一化：

\[
\hat{w}_c = \frac{w_c}{\sum_{k \in C} w_k}
\]

最终 slot reward：

\[
R_{slot} = \sum_{c \in C} \hat{w}_c \cdot Score_c
\]

其范围为：

\[
R_{slot} \in [0, 1]
\]

---

## 2.6 示例

假设输出为：

```json
{
  "objects": [
    {"slot": "woman", "status": "present"},
    {"slot": "bench", "status": "present"},
    {"slot": "trees", "status": "weak"}
  ],
  "attributes": [
    {"slot": "blue dress", "status": "present"}
  ],
  "counts": [
    {"slot": "one woman", "status": "present"}
  ],
  "relations": [
    {"slot": "woman sits on bench", "status": "present"}
  ],
  "scene_background": [
    {"slot": "park", "status": "weak"}
  ]
}
```

则：

- objects = \((1.0 + 1.0 + 0.5)/3 = 0.8333\)
- attributes = \(1.0\)
- counts = \(1.0\)
- relations = \(1.0\)
- scene_background = \(0.5\)

总分：

\[
R_{slot} =
0.30 \cdot 0.8333 +
0.20 \cdot 1.0 +
0.15 \cdot 1.0 +
0.20 \cdot 1.0 +
0.15 \cdot 0.5
\]

\[
R_{slot} = 0.875
\]

---

# 3. Pointillism Style Reward

---

## 3.1 输出结构

VLM style 检查部分格式如下：

```json
{
  "style_check": {
    "discrete_dot_marks": {"status": "strong|moderate|none", "evidence": "..."},
    "separated_color_touches": {"status": "strong|moderate|none", "evidence": "..."},
    "dot_based_form_building": {"status": "strong|moderate|none", "evidence": "..."},
    "style_coverage": {"status": "strong|moderate|none", "evidence": "..."},
    "style_consistency": {"status": "strong|moderate|none", "evidence": "..."},
    "non_pointillist_conflict": {"status": "strong|moderate|none", "evidence": "..."}
  }
}
```

---

## 3.2 状态到数值映射

定义：

```python
STYLE_MAP = {
    "strong": 1.0,
    "moderate": 0.5,
    "none": 0.0
}
```

含义：

- `strong`：该点彩特征明确存在
- `moderate`：部分存在、不稳定或局部存在
- `none`：基本不存在

---

## 3.3 风格项权重

推荐权重：

```python
STYLE_WEIGHTS = {
    "discrete_dot_marks": 0.22,
    "separated_color_touches": 0.18,
    "dot_based_form_building": 0.22,
    "style_coverage": 0.14,
    "style_consistency": 0.14,
    "non_pointillist_conflict": 0.10
}
```

设计考虑：

- 最核心的是：
  - 是否有明显点状笔触
  - 是否由点状/小色块构成形体
- coverage / consistency 次之
- `non_pointillist_conflict` 是负向冲突项，但这里已经被改写为“冲突是否被有效限制”，因此仍按正向 reward 处理

---

## 3.4 总 Style Reward

设 6 个风格项分数分别为 \(t_i\)，对应权重为 \(v_i\)。

则：

\[
R_{style} = \sum_{i=1}^{6} v_i \cdot t_i
\]

其中：

\[
R_{style} \in [0,1]
\]

若某个字段缺失，建议：

- 将其视为无效项
- 对剩余项权重重新归一化

---

## 3.5 示例

若输出为：

```json
{
  "style_check": {
    "discrete_dot_marks": {"status": "strong"},
    "separated_color_touches": {"status": "moderate"},
    "dot_based_form_building": {"status": "strong"},
    "style_coverage": {"status": "strong"},
    "style_consistency": {"status": "moderate"},
    "non_pointillist_conflict": {"status": "moderate"}
  }
}
```

对应数值：

- discrete_dot_marks = 1.0
- separated_color_touches = 0.5
- dot_based_form_building = 1.0
- style_coverage = 1.0
- style_consistency = 0.5
- non_pointillist_conflict = 0.5

则：

\[
R_{style} =
0.22 \cdot 1.0 +
0.18 \cdot 0.5 +
0.22 \cdot 1.0 +
0.14 \cdot 1.0 +
0.14 \cdot 0.5 +
0.10 \cdot 0.5
\]

\[
R_{style} = 0.79
\]

---

# 4. Artifact Penalty

---

## 4.1 输出结构

artifact 检查部分如下：

```json
{
  "artifact_check": {
    "anatomy_breakage": {"severity": "none|minor|major", "evidence": "..."},
    "object_geometry_error": {"severity": "none|minor|major", "evidence": "..."},
    "part_duplication_or_loss": {"severity": "none|minor|major", "evidence": "..."},
    "boundary_corruption": {"severity": "none|minor|major", "evidence": "..."},
    "perspective_structure_error": {"severity": "none|minor|major", "evidence": "..."},
    "local_texture_corruption": {"severity": "none|minor|major", "evidence": "..."},
    "global_structure_failure": {"severity": "none|minor|major", "evidence": "..."}
  }
}
```

---

## 4.2 严重度到 penalty 数值映射

定义：

```python
ARTIFACT_MAP = {
    "none": 0.0,
    "minor": 0.4,
    "major": 1.0
}
```

含义：

- `none`：无显著结构问题
- `minor`：有可见问题，但局部、轻度
- `major`：明显、严重、影响整体结构理解

这里采用 **非线性映射**，使 major artifact 的惩罚明显高于 minor artifact。

---

## 4.3 artifact 项权重

推荐：

```python
ARTIFACT_WEIGHTS = {
    "anatomy_breakage": 0.16,
    "object_geometry_error": 0.16,
    "part_duplication_or_loss": 0.16,
    "boundary_corruption": 0.10,
    "perspective_structure_error": 0.14,
    "local_texture_corruption": 0.10,
    "global_structure_failure": 0.18
}
```

设计考虑：

- `global_structure_failure` 最严重，权重最高
- anatomy / geometry / duplication 通常最常见且影响大
- boundary / local texture 更局部，权重略低

---

## 4.4 总 Artifact Penalty

设各 artifact 项 penalty 值为 \(a_i\)，权重为 \(u_i\)。

则总 penalty：

\[
P_{artifact} = \sum_i u_i \cdot a_i
\]

范围：

\[
P_{artifact} \in [0,1]
\]

若有缺失项，则同样对有效项权重重新归一化。

---

## 4.5 示例

假设输出为：

```json
{
  "artifact_check": {
    "anatomy_breakage": {"severity": "minor"},
    "object_geometry_error": {"severity": "none"},
    "part_duplication_or_loss": {"severity": "none"},
    "boundary_corruption": {"severity": "minor"},
    "perspective_structure_error": {"severity": "none"},
    "local_texture_corruption": {"severity": "none"},
    "global_structure_failure": {"severity": "none"}
  }
}
```

对应 penalty 值：

- anatomy_breakage = 0.4
- object_geometry_error = 0.0
- part_duplication_or_loss = 0.0
- boundary_corruption = 0.4
- perspective_structure_error = 0.0
- local_texture_corruption = 0.0
- global_structure_failure = 0.0

则：

\[
P_{artifact} =
0.16 \cdot 0.4 +
0.16 \cdot 0.0 +
0.16 \cdot 0.0 +
0.10 \cdot 0.4 +
0.14 \cdot 0.0 +
0.10 \cdot 0.0 +
0.18 \cdot 0.0
\]

\[
P_{artifact} = 0.104
\]

---

# 5. 最终组合方式

---

## 5.1 分开保存

建议训练和分析时至少保留三个独立量：

- \(R_{slot}\)
- \(R_{style}\)
- \(P_{artifact}\)

这样便于：

- 做 ablation
- 看 reward 来源
- 排查模型偏置

---

## 5.2 组合成单一 reward

如果必须组合成一个总 reward，推荐线性形式：

\[
R_{final} = \alpha R_{slot} + \beta R_{style} - \gamma P_{artifact}
\]

其中推荐初值：

```python
alpha = 0.6
beta = 0.4
gamma = 0.5
```

这是一个较稳妥的起点。

解释：

- slot adherence 仍然最重要
- pointillism style 是额外正向奖励
- artifact 作为惩罚项，力度不能过轻，但也不要直接压死全部 reward

---

## 5.3 截断

建议最终做范围裁剪：

\[
R_{final} = \min(1, \max(0, R_{final}))
\]

即保证最终 reward 落在：

\[
[0, 1]
\]

---

## 5.4 示例

若：

- \(R_{slot} = 0.875\)
- \(R_{style} = 0.79\)
- \(P_{artifact} = 0.104\)

则：

\[
R_{final} = 0.6 \cdot 0.875 + 0.4 \cdot 0.79 - 0.5 \cdot 0.104
\]

\[
R_{final} = 0.525 + 0.316 - 0.052 = 0.789
\]

最终：

\[
R_{final} = 0.789
\]

---

# 6. 缺失字段与异常处理

---

## 6.1 缺失类别

若 slot 中某个类别为空列表：

- 该类别不计分
- 对剩余类别权重重新归一化

例如没有 `counts`，则其 0.15 权重分配给剩余有效类别。

---

## 6.2 缺失单个字段

若某个预期 item 不存在：

- 推荐记日志
- 跳过该项
- 对当前层权重重归一化

---

## 6.3 非法标签

若出现不在定义范围内的标签：

- 推荐记为异常
- 可选择：
  - **严格模式**：直接报错
  - **容错模式**：映射为最保守值

推荐容错映射：

- 未知 slot status → `absent`
- 未知 style status → `none`
- 未知 artifact severity → `major`

即默认偏保守，防止错误 JSON 虚增 reward。

---

# 7. 推荐实现伪代码

```python
SLOT_MAP = {"present": 1.0, "weak": 0.5, "absent": 0.0}
STYLE_MAP = {"strong": 1.0, "moderate": 0.5, "none": 0.0}
ARTIFACT_MAP = {"none": 0.0, "minor": 0.4, "major": 1.0}

CATEGORY_WEIGHTS = {
    "objects": 0.30,
    "attributes": 0.20,
    "counts": 0.15,
    "relations": 0.20,
    "scene_background": 0.15
}

STYLE_WEIGHTS = {
    "discrete_dot_marks": 0.22,
    "separated_color_touches": 0.18,
    "dot_based_form_building": 0.22,
    "style_coverage": 0.14,
    "style_consistency": 0.14,
    "non_pointillist_conflict": 0.10
}

ARTIFACT_WEIGHTS = {
    "anatomy_breakage": 0.16,
    "object_geometry_error": 0.16,
    "part_duplication_or_loss": 0.16,
    "boundary_corruption": 0.10,
    "perspective_structure_error": 0.14,
    "local_texture_corruption": 0.10,
    "global_structure_failure": 0.18
}
```

```python
def weighted_average(values, weights):
    total_w = sum(weights)
    if total_w == 0:
        return 0.0
    return sum(v * w for v, w in zip(values, weights)) / total_w
```

```python
def compute_slot_reward(slot_json):
    cat_scores = []
    cat_weights = []

    for cat, w in CATEGORY_WEIGHTS.items():
        items = slot_json.get(cat, [])
        if not items:
            continue
        vals = [SLOT_MAP.get(x.get("status", ""), 0.0) for x in items]
        score = sum(vals) / len(vals)
        cat_scores.append(score)
        cat_weights.append(w)

    return weighted_average(cat_scores, cat_weights)
```

```python
def compute_style_reward(style_json):
    vals, ws = [], []
    style_check = style_json.get("style_check", {})
    for k, w in STYLE_WEIGHTS.items():
        if k not in style_check:
            continue
        status = style_check[k].get("status", "")
        vals.append(STYLE_MAP.get(status, 0.0))
        ws.append(w)
    return weighted_average(vals, ws)
```

```python
def compute_artifact_penalty(style_json):
    vals, ws = [], []
    artifact_check = style_json.get("artifact_check", {})
    for k, w in ARTIFACT_WEIGHTS.items():
        if k not in artifact_check:
            continue
        sev = artifact_check[k].get("severity", "")
        vals.append(ARTIFACT_MAP.get(sev, 1.0))
        ws.append(w)
    return weighted_average(vals, ws)
```

```python
def compute_final_reward(slot_json, style_json,
                         alpha=0.6, beta=0.4, gamma=0.5):
    r_slot = compute_slot_reward(slot_json)
    r_style = compute_style_reward(style_json)
    p_art = compute_artifact_penalty(style_json)

    final_reward = alpha * r_slot + beta * r_style - gamma * p_art
    final_reward = max(0.0, min(1.0, final_reward))

    return {
        "slot_reward": r_slot,
        "style_reward": r_style,
        "artifact_penalty": p_art,
        "final_reward": final_reward
    }
```

---

# 8. 推荐实践

## 8.1 日志中保留 item 级结果

不要只保留最终 reward，建议同时保存：

- 原始 JSON
- 每个 item 的映射值
- 每层聚合结果
- 最终 reward

这样便于 error analysis。

---

## 8.2 先固定权重，再做 ablation

建议先使用本文默认权重跑通一版，再尝试：

- uniform weights
- 提高 relation / counts 权重
- 提高 artifact penalty 系数
- style-only / slot-only ablation

---

## 8.3 将 hard coding 与 prompt 严格对齐

hard coding 依赖标签集合固定，因此必须保证 prompt 中明确要求：

- slot 只能输出 `present / weak / absent`
- style 只能输出 `strong / moderate / none`
- artifact 只能输出 `none / minor / major`

否则 parser 和 scorer 会不稳定。

---

# 9. 最终结论

本文 hard coding 方案可概括为：

- **Slot 部分**：  
  item 级三值判断，类别内平均，类别间加权，得到 \(R_{slot}\)

- **Style 部分**：  
  六项点彩风格证据加权平均，得到 \(R_{style}\)

- **Artifact 部分**：  
  七项结构错误严重度加权平均，得到 \(P_{artifact}\)

- **最终 reward**：  

\[
R_{final} = \alpha R_{slot} + \beta R_{style} - \gamma P_{artifact}
\]

并裁剪到 \([0,1]\)。