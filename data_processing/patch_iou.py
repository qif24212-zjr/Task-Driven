"""Confidence-weighted patch IoU grouped by ordered semantic index."""
import numpy as np

from .coordinate_transform import transform_boxes_to_clip
from .detection_schema import validate
from .patch_grid import create_patch_grid


def compute_iou(patches, boxes):
    patches = np.asarray(patches, dtype=np.float64).reshape(-1, 4)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    lo = np.maximum(patches[:, None, :2], boxes[None, :, :2])
    hi = np.minimum(patches[:, None, 2:], boxes[None, :, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=-1)
    area_left = np.maximum(patches[:, 2:] - patches[:, :2], 0).prod(axis=-1)
    area_right = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=-1)
    union = area_left[:, None] + area_right[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)


def compute_grounding_prior(patches, boxes, scores, indices, num_prompts):
    scores = np.asarray(scores, dtype=np.float64)
    indices = np.asarray(indices)
    overlaps = compute_iou(patches, boxes)
    if (scores.shape != (overlaps.shape[1],) or indices.shape != scores.shape
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or (indices.size and not np.issubdtype(indices.dtype, np.integer))
            or np.any((indices < 0) | (indices >= num_prompts))):
        raise ValueError("Invalid detection scores or semantic indices")
    result = np.zeros((len(patches), num_prompts), dtype=np.float32)
    weighted = overlaps * scores
    for j in range(num_prompts):
        result[:, j] = weighted[:, indices == j].max(axis=1, initial=0.)
    if not np.all((result >= 0) & (result <= 1)):
        raise ValueError("Grounding prior is outside [0, 1]")
    return result


def build_grounding_matrix(detection, metadata, patch_size=14, prompts=None):
    validate(detection)
    size = [detection["image_width"], detection["image_height"]]
    if tuple(size) != tuple(metadata["original_size"]):
        raise ValueError("Detection dimensions do not match the preprocessing trace")
    labels = detection["prompts"]
    prompts = list(labels if prompts is None else prompts)
    if len(set(labels)) != len(labels):
        raise ValueError("Label-only detections cannot disambiguate duplicate source prompts")
    if set(prompts) - set(labels):
        raise ValueError("Grounding prompt was not queried by the detector")
    # Resolve the JSON label once to a source prompt index. Repeated requested
    # cues are separate columns and reuse the evidence for their source index.
    by_label = {label: idx for idx, label in enumerate(labels)}
    items = detection["detections"]
    boxes = transform_boxes_to_clip([d["bbox_xyxy"] for d in items], metadata)
    grid = create_patch_grid(metadata["clip_input_size"], patch_size)
    prior = compute_grounding_prior(grid, boxes, [d["confidence"] for d in items],
                                    [by_label[d["label"]] for d in items], len(labels))
    return prior[:, [by_label[p] for p in prompts]]
