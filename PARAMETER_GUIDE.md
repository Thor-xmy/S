# SAM3 跟踪优化参数指南

本指南详细说明如何修改 SAM3 的参数来减少物体跟踪混淆（Object 2 被识别成 Object 1）。

## 参数位置概览

所有关键参数都在 `/home/thor/sam3/sam3/model_builder.py` 中。

---

## 1. IoU 匹配阈值 (assoc_iou_thresh)

**问题**: 当两个物体重叠时，IoU 阈值太低会导致错误匹配。

**位置**: [model_builder.py:724](sam3/model_builder.py#L724)

```python
model = Sam3VideoInferenceWithInstanceInteractivity(
    detector=detector,
    tracker=tracker,
    score_threshold_detection=0.5,
    assoc_iou_thresh=0.1,  # ← 修改这个
    det_nms_thresh=0.1,
    new_det_thresh=0.7,
    ...
)
```

**推荐值**: 0.3 ~ 0.5

| 值 | 效果 |
|---|---|
| 0.1 (默认) | 宽松匹配，可能混淆相似物体 |
| 0.3 | 适中匹配，平衡准确性和召回率 |
| 0.5 | 严格匹配，减少混淆但可能漏检 |

**修改示例**:
```python
assoc_iou_thresh=0.3,
```

---

## 2. 跟踪记忆帧数 (num_maskmem)

**问题**: 默认只记住过去 7 帧，历史信息不足。

**位置**: [model_builder.py:454](sam3/model_builder.py#L454)

```python
def build_tracker(apply_temporal_disambiguation: bool, ...):
    model = Sam3TrackerPredictor(
        image_size=1008,
        num_maskmem=7,  # ← 修改这个
        backbone=backbone,
        ...
    )
```

**推荐值**: 15 ~ 20

| 值 | 效果 |
|---|---|
| 7 (默认) | 只记住最近 7 帧 |
| 15 | 记住更多历史信息，帮助跟踪快速移动物体 |
| 20 | 最大推荐值，增加显存使用 |

**修改示例**:
```python
num_maskmem=15,
```

---

## 3. 非重叠掩码输出 (non_overlap_masks_for_output)

**问题**: 输出的掩码可能重叠，导致视觉混淆。

**位置**: [model_builder.py:472](sam3/model_builder.py#L472)

```python
def build_tracker(...):
    model = Sam3TrackerPredictor(
        ...
        non_overlap_masks_for_mem_enc=False,
        non_overlap_masks_for_output=False,  # ← 修改这个
        ...
    )
```

**推荐值**: True

| 值 | 效果 |
|---|---|
| False (默认) | 允许掩码重叠 |
| True | 确保输出的掩码不重叠 |

**修改示例**:
```python
non_overlap_masks_for_output=True,
```

---

## 4. 检测置信度阈值 (score_threshold_detection)

**问题**: 低置信度检测会引入噪声。

**位置**: [model_builder.py:723](sam3/model_builder.py#L723)

```python
model = Sam3VideoInferenceWithInstanceInteractivity(
    detector=detector,
    tracker=tracker,
    score_threshold_detection=0.5,  # ← 修改这个
    assoc_iou_thresh=0.1,
    det_nms_thresh=0.1,
    new_det_thresh=0.7,
    ...
)
```

**推荐值**: 0.6 ~ 0.8

| 值 | 效果 |
|---|---|
| 0.5 (默认) | 允许较低置信度的检测 |
| 0.6 | 过滤更多低质量检测 |
| 0.8 | 只保留高置信度检测 |

**修改示例**:
```python
score_threshold_detection=0.7,
```

---

## 5. 新检测阈值 (new_det_thresh)

**问题**: 太容易创建新跟踪会导致 ID 切换。

**位置**: [model_builder.py:726](sam3/model_builder.py#L726)

```python
model = Sam3VideoInferenceWithInstanceInteractivity(
    ...
    new_det_thresh=0.7,  # ← 修改这个
    ...
)
```

**推荐值**: 0.8 ~ 0.9

| 值 | 效果 |
|---|---|
| 0.7 (默认) | 相对容易创建新跟踪 |
| 0.8 | 只有高置信度才创建新跟踪 |
| 0.9 | 非常严格，减少误触发 |

**修改示例**:
```python
new_det_thresh=0.85,
```

---

## 6. 时间消歧 (apply_temporal_disambiguation)

**问题**: 不使用记忆选择会导致重叠物体混淆。

**位置**: [model_builder.py:660](sam3/model_builder.py#L660) 和 [483](sam3/model_builder.py#L483)

```python
def build_sam3_video_model(
    ...
    apply_temporal_disambiguation: bool = True,  # ← 确保这个是 True
    ...
):
    tracker = build_tracker(apply_temporal_disambiguation=apply_temporal_disambiguation)

def build_tracker(...):
    model = Sam3TrackerPredictor(
        ...
        use_memory_selection=apply_temporal_disambiguation,  # ← 确保这个是 True
        ...
    )
```

**推荐值**: True (已默认)

**说明**: 这个参数默认已经是 True，使用记忆选择机制帮助处理物体重叠。

---

## 推荐的参数组合

### 保守配置（减少混淆但可能漏检）

```python
# 在 model_builder.py 中修改:
num_maskmem=15,
assoc_iou_thresh=0.4,
score_threshold_detection=0.7,
new_det_thresh=0.85,
non_overlap_masks_for_output=True,
```

### 平衡配置（推荐）

```python
# 在 model_builder.py 中修改:
num_maskmem=15,
assoc_iou_thresh=0.3,
score_threshold_detection=0.6,
new_det_thresh=0.8,
non_overlap_masks_for_output=True,
```

### 激进配置（保持高召回率）

```python
# 在 model_builder.py 中修改:
num_maskmem=20,
assoc_iou_thresh=0.2,
score_threshold_detection=0.55,
new_det_thresh=0.75,
non_overlap_masks_for_output=True,
```

---

## 如何应用这些修改

### 方法 1: 直接修改 model_builder.py

1. 备份原文件:
```bash
cp sam3/model_builder.py sam3/model_builder.py.backup
```

2. 编辑 `sam3/model_builder.py`，找到上述参数位置并修改

3. 重新运行脚本

### 方法 2: 创建自定义构建函数

在你的脚本中创建一个自定义的模型构建函数，复制 `build_sam3_video_model` 并修改参数。

---

## 验证修改效果

运行后对比：
1. 样本帧可视化 (`outputs/frame_*.png`)
2. 输出视频 (`outputs/surgical_tool_detection.mp4`)
3. 检查物体 ID 是否稳定，没有频繁切换

---

## 常见问题

### Q: 提高阈值后检测不到物体怎么办？
A: 适当降低阈值，在准确性和召回率之间找到平衡。

### Q: 物体 ID 仍然频繁切换？
A: 尝试同时提高 `assoc_iou_thresh` 和 `new_det_thresh`。

### Q: 显存不足？
A: 减少 `num_maskmem` 的值。
