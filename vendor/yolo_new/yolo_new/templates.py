"""Position-template construction and component-ID assignment.

The detector emits anonymous instances. This module maps those instances to
ordered glyph component slots without putting the component vocabulary in the
YOLO classification head.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def polygon_feature(points: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Return normalized center, box and area for one polygon."""

    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(array) == 0:
        return {
            "center": [0.0, 0.0],
            "bbox": [0.0, 0.0, 0.0, 0.0],
            "area": 0.0,
        }

    minimum = array.min(axis=0)
    maximum = array.max(axis=0)
    bbox = [float(minimum[0]), float(minimum[1]), float(maximum[0]), float(maximum[1])]
    center = ((minimum + maximum) * 0.5).tolist()

    if len(array) >= 3:
        shifted = np.roll(array, -1, axis=0)
        area = 0.5 * abs(float(np.sum(array[:, 0] * shifted[:, 1] - shifted[:, 0] * array[:, 1])))
    else:
        area = 0.0
    if area <= 1e-9:
        area = max(0.0, (maximum[0] - minimum[0]) * (maximum[1] - minimum[1]))

    return {"center": [float(center[0]), float(center[1])], "bbox": bbox, "area": float(area)}


def merge_polygon_features(polygons: Iterable[Sequence[Sequence[float]]]) -> dict[str, Any]:
    """Approximate a multi-subpath component with one normalized feature."""

    arrays = [np.asarray(points, dtype=np.float64).reshape(-1, 2) for points in polygons]
    arrays = [array for array in arrays if len(array)]
    if not arrays:
        return polygon_feature([])

    points = np.concatenate(arrays, axis=0)
    feature = polygon_feature(points)
    # Keep the sum of subpath areas as a more useful scale signal than the
    # area of the convex envelope formed by concatenating their vertices.
    feature["area"] = float(sum(polygon_feature(array)["area"] for array in arrays))
    return feature


def _median(values: Sequence[Sequence[float]]) -> list[float]:
    if not values:
        return []
    return np.median(np.asarray(values, dtype=np.float64), axis=0).astype(float).tolist()


def build_templates(samples: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Build robust per-glyph slot templates from prepared manifest entries."""

    by_glyph: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        glyph = sample.get("glyph_name")
        if glyph:
            by_glyph[str(glyph)].append(sample)

    glyph_templates: dict[str, Any] = {}
    for glyph, glyph_samples in sorted(by_glyph.items()):
        component_ids: list[int | None] = []
        for sample in glyph_samples:
            expected = sample.get("expected_component_ids", [])
            if len(expected) > len(component_ids):
                component_ids.extend([None] * (len(expected) - len(component_ids)))
            for index, value in enumerate(expected):
                if component_ids[index] is None:
                    component_ids[index] = int(value)

        slot_values: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for sample in glyph_samples:
            for slot in sample.get("groups", []):
                slot_index = slot.get("slot_index")
                if slot_index is None:
                    continue
                slot_values[int(slot_index)].append(slot)
                if int(slot_index) >= len(component_ids):
                    component_ids.extend([None] * (int(slot_index) + 1 - len(component_ids)))
                if component_ids[int(slot_index)] is None and slot.get("component_id") is not None:
                    component_ids[int(slot_index)] = int(slot["component_id"])

        slots = []
        for slot_index in range(len(component_ids)):
            values = slot_values.get(slot_index, [])
            if not values:
                slots.append(
                    {
                        "slot_index": slot_index,
                        "component_id": component_ids[slot_index],
                        "center": None,
                        "bbox": None,
                        "area": None,
                        "samples": 0,
                    }
                )
                continue
            slots.append(
                {
                    "slot_index": slot_index,
                    "component_id": component_ids[slot_index],
                    "center": _median([value["center"] for value in values]),
                    "bbox": _median([value["bbox"] for value in values]),
                    "area": float(np.median([float(value.get("area", 0.0)) for value in values])),
                    "samples": len(values),
                }
            )

        glyph_templates[glyph] = {
            "component_ids": component_ids,
            "sample_count": len(glyph_samples),
            "slots": slots,
        }

    return {
        "version": 1,
        "coordinate_system": "normalized_xy",
        "assignment": {
            "primary_cost": "0.55*center_distance + 0.35*(1-box_iou) + 0.10*log_area_distance",
            "extra_predictions": "nearest_slot",
        },
        "glyphs": glyph_templates,
    }


def save_templates(templates: Mapping[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(templates, ensure_ascii=False, indent=2), encoding="utf-8")


def load_templates(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_glyph_from_stem(stem: str, glyph_map: Mapping[str, Any]) -> str | None:
    """Resolve ``font_glyph`` stems without assuming a font-name format."""

    suffix = stem.rsplit("_", 1)[-1]
    if suffix in glyph_map:
        return suffix
    candidates = [glyph for glyph in glyph_map if stem.endswith("_" + glyph)]
    if candidates:
        return max(candidates, key=len)
    return None


def _box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = first_area + second_area - intersection
    return intersection / union if union > 1e-12 else 0.0


def _assignment_cost(prediction: Mapping[str, Any], slot: Mapping[str, Any]) -> float:
    if slot.get("center") is None or slot.get("bbox") is None:
        return 2.0
    center_distance = float(np.linalg.norm(np.asarray(prediction["center"]) - np.asarray(slot["center"])))
    center_distance /= math.sqrt(2.0)
    box_cost = 1.0 - _box_iou(prediction["bbox"], slot["bbox"])
    prediction_area = max(float(prediction.get("area", 0.0)), 1e-8)
    slot_area = max(float(slot.get("area", 0.0)), 1e-8)
    log_area_distance = min(abs(math.log(prediction_area / slot_area)), 2.0) / 2.0
    return 0.55 * center_distance + 0.35 * box_cost + 0.10 * log_area_distance


def _linear_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    if cost.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment

        rows, columns = linear_sum_assignment(cost)
        return list(zip(rows.tolist(), columns.tolist()))
    except ImportError:
        pairs = []
        available_rows = set(range(cost.shape[0]))
        available_columns = set(range(cost.shape[1]))
        while available_rows and available_columns:
            best = min(
                ((cost[row, column], row, column) for row in available_rows for column in available_columns),
                key=lambda item: item[0],
            )
            _, row, column = best
            pairs.append((row, column))
            available_rows.remove(row)
            available_columns.remove(column)
        return pairs


def assign_predictions(
    predictions: Sequence[Mapping[str, Any]],
    glyph_template: Mapping[str, Any] | None,
    auxiliary_costs: Sequence[Sequence[float]] | None = None,
    auxiliary_weight: float = 0.0,
    primary_cost_threshold: float = 1.35,
    extra_cost_threshold: float = 1.75,
) -> list[dict[str, Any]]:
    """Assign anonymous detections to glyph slots and restore component IDs."""

    if not predictions:
        return []
    slots = [slot for slot in (glyph_template or {}).get("slots", []) if slot.get("center") is not None]
    if not slots:
        return [
            {
                "prediction_index": index,
                "slot_index": None,
                "component_id": None,
                "cost": None,
                "primary": False,
                "resolved": False,
            }
            for index in range(len(predictions))
        ]

    base_cost = np.asarray([[_assignment_cost(prediction, slot) for slot in slots] for prediction in predictions])
    auxiliary = None
    if auxiliary_costs is not None:
        candidate = np.asarray(auxiliary_costs, dtype=np.float64)
        if candidate.shape == base_cost.shape:
            auxiliary = np.clip(candidate, 0.0, None)
    weight = float(np.clip(auxiliary_weight, 0.0, 1.0)) if auxiliary is not None else 0.0
    cost = (1.0 - weight) * base_cost + weight * auxiliary if auxiliary is not None else base_cost
    pairs = _linear_assignment(cost)
    assignments: list[dict[str, Any]] = []
    used_predictions: set[int] = set()

    for prediction_index, slot_position in pairs:
        value = float(cost[prediction_index, slot_position])
        if value > primary_cost_threshold:
            continue
        slot = slots[slot_position]
        assignments.append(
            {
                "prediction_index": prediction_index,
                "slot_index": int(slot["slot_index"]),
                "component_id": slot.get("component_id"),
                "cost": value,
                "field_cost": float(auxiliary[prediction_index, slot_position]) if auxiliary is not None else None,
                "primary": True,
                "resolved": slot.get("component_id") is not None,
            }
        )
        used_predictions.add(prediction_index)

    # A component may contain several disconnected subpaths. Attach extra
    # detections to the nearest slot after the one-to-one initialization.
    for prediction_index in range(len(predictions)):
        if prediction_index in used_predictions:
            continue
        slot_position = int(np.argmin(cost[prediction_index]))
        value = float(cost[prediction_index, slot_position])
        if value > extra_cost_threshold:
            assignments.append(
                {
                    "prediction_index": prediction_index,
                    "slot_index": None,
                    "component_id": None,
                    "cost": value,
                    "field_cost": float(auxiliary[prediction_index, slot_position]) if auxiliary is not None else None,
                    "primary": False,
                    "resolved": False,
                }
            )
            continue
        slot = slots[slot_position]
        assignments.append(
            {
                "prediction_index": prediction_index,
                "slot_index": int(slot["slot_index"]),
                "component_id": slot.get("component_id"),
                "cost": value,
                "field_cost": float(auxiliary[prediction_index, slot_position]) if auxiliary is not None else None,
                "primary": False,
                "resolved": slot.get("component_id") is not None,
            }
        )

    return sorted(assignments, key=lambda item: int(item["prediction_index"]))
