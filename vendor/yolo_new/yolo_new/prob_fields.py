"""Probability-field evidence for restoring component IDs from masks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


def load_glyph_fields(fields_dir: str | Path, glyph: str) -> dict[str, np.ndarray] | None:
    """Load one glyph's component probability maps lazily."""

    path = Path(fields_dir) / f"{glyph}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return {str(key): np.asarray(data[key], dtype=np.float32) for key in data.files}


def _canonical_polygons(
    polygons: Sequence[Sequence[Sequence[float]]],
    resolution: int,
    target_frac: float,
) -> list[np.ndarray]:
    """Normalize all detections using the predicted glyph union bbox."""

    arrays = [np.asarray(points, dtype=np.float64).reshape(-1, 2) for points in polygons]
    arrays = [array for array in arrays if len(array)]
    if not arrays:
        return []
    all_points = np.concatenate(arrays, axis=0)
    minimum = all_points.min(axis=0)
    maximum = all_points.max(axis=0)
    width, height = maximum - minimum
    longest = max(float(width), float(height))
    scale = (float(target_frac) * float(resolution) / longest) if longest > 1e-9 else 1.0
    source_center = (minimum + maximum) * 0.5
    destination_center = np.asarray([resolution / 2.0, resolution / 2.0])
    return [(array - source_center) * scale + destination_center for array in arrays]


def _polygon_mask(points: np.ndarray, resolution: int) -> np.ndarray:
    mask = np.zeros((resolution, resolution), dtype=np.uint8)
    clipped = np.asarray(points, dtype=np.float64).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, resolution - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, resolution - 1)
    if len(clipped) >= 3:
        cv2.fillPoly(mask, [np.rint(clipped).astype(np.int32)], 1)
    return mask.astype(bool)


def field_costs_for_slots(
    polygons: Sequence[Sequence[Sequence[float]]],
    slots: Sequence[Mapping[str, Any]],
    fields: Mapping[str, np.ndarray],
    resolution: int = 512,
    target_frac: float = 0.9,
    eps: float = 1e-2,
) -> np.ndarray:
    """Return normalized negative log-likelihood costs for prediction/slot pairs."""

    normalized = _canonical_polygons(polygons, resolution=resolution, target_frac=target_frac)
    costs = np.ones((len(normalized), len(slots)), dtype=np.float64)
    if not normalized or not slots:
        return costs
    masks = [_polygon_mask(points, resolution) for points in normalized]
    floor = max(float(eps), 1e-6)
    denominator = max(-math.log(floor), 1e-9)
    resized: dict[str, np.ndarray | None] = {}
    for slot_position, slot in enumerate(slots):
        component_id = slot.get("component_id")
        key = str(component_id) if component_id is not None else ""
        if key not in resized:
            field = fields.get(key)
            if field is not None and field.shape != (resolution, resolution):
                field = cv2.resize(field, (resolution, resolution), interpolation=cv2.INTER_LINEAR)
            resized[key] = field
        field = resized[key]
        if field is None:
            continue
        field = np.clip(np.asarray(field, dtype=np.float32), floor, 1.0)
        for prediction_index, mask in enumerate(masks):
            if not mask.any():
                continue
            log_probability = float(np.log(field[mask]).mean())
            costs[prediction_index, slot_position] = float(
                np.clip(-log_probability / denominator, 0.0, 1.0)
            )
    return costs

