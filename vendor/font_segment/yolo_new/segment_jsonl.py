#!/usr/bin/env python3
"""Connect yolo_new masks/boxes to font_segment SVG reconstruction.

yolo_new produces anonymous instance masks and boxes. Its templates and
probability fields restore component IDs. font_segment then assigns the
original SVG curves to those restored IDs. Box, mask-overlap, template-box,
and nearest-point assignment remain whole-subpath fallbacks.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import cairosvg
import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO


HERE = Path(__file__).resolve().parent
FONT_SEGMENT_ROOT = HERE.parent
YOLO_NEW_ROOT = FONT_SEGMENT_ROOT.parent / "yolo_new"
sys.path.insert(0, str(YOLO_NEW_ROOT))
sys.path.insert(1, str(FONT_SEGMENT_ROOT))

from inference_json_ import remove_hole_masks_by_fg_ratio, resize_mask  # noqa: E402
from utils_debug import classify_key_points, get_outline_info  # noqa: E402
from yolo_new.prob_fields import field_costs_for_slots, load_glyph_fields  # noqa: E402
from yolo_new.templates import assign_predictions, load_templates, polygon_feature  # noqa: E402


def render_glyph_image(glyph_path: str, resolution: int) -> Image.Image:
    svg = (
        f'<svg width="{resolution}" height="{resolution}" '
        f'viewBox="0 0 {resolution} {resolution}" '
        'xmlns="http://www.w3.org/2000/svg">'
        f'<path d="{glyph_path}" fill="black" stroke="black" stroke-width="1"/>'
        '</svg>'
    )
    png = cairosvg.svg2png(
        bytestring=svg.encode("utf-8"),
        output_width=resolution,
        output_height=resolution,
        background_color="white",
    )
    return Image.open(io.BytesIO(png)).convert("RGB")


def extract_predictions(result: Any) -> list[dict[str, Any]]:
    """Extract yolo_new-compatible normalized polygon features."""
    height, width = result.orig_img.shape[:2]
    masks = getattr(result, "masks", None)
    polygons = list(masks.xy) if masks is not None and masks.xy is not None else []
    boxes = result.boxes.xyxy.detach().cpu().numpy() if result.boxes is not None else []
    confidences = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None else []
    predictions = []
    for index, polygon in enumerate(polygons):
        points = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
        if len(points) < 3:
            continue
        points[:, 0] = np.clip(points[:, 0], 0, max(width - 1, 0))
        points[:, 1] = np.clip(points[:, 1], 0, max(height - 1, 0))
        normalized = points / np.asarray([max(width, 1), max(height, 1)], dtype=np.float64)
        predictions.append({
            "prediction_index": index,
            "confidence": float(confidences[index]) if index < len(confidences) else None,
            "polygon": points.tolist(),
            **polygon_feature(normalized.tolist()),
        })
    if predictions or len(boxes) == 0:
        return predictions
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = [float(value) for value in box]
        points = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        normalized = points / np.asarray([max(width, 1), max(height, 1)], dtype=np.float64)
        predictions.append({
            "prediction_index": index,
            "confidence": float(confidences[index]) if index < len(confidences) else None,
            "polygon": points.tolist(),
            **polygon_feature(normalized.tolist()),
        })
    return predictions


def build_component_inputs(result: Any, image: Image.Image, assignments: list[dict[str, Any]], resolution: int, hole_ratio: float):
    """Merge anonymous masks by restored component ID and keep matching boxes."""
    if result.boxes is None or result.boxes.cls is None or len(result.boxes.cls) == 0:
        return {}, None, None
    boxes = result.boxes.xyxy.detach().cpu()
    if result.masks is None or result.masks.data is None:
        return {}, boxes, torch.zeros(len(boxes), dtype=torch.long)
    masks = resize_mask(result.masks.data, resolution=resolution)
    instance_masks = {i: masks[i].detach().cpu().bool() for i in range(len(masks))}
    foreground = torch.from_numpy(np.asarray(image.convert("L")) < 200).bool()
    cleaned, _ = remove_hole_masks_by_fg_ratio(
        instance_masks, {i: 0 for i in instance_masks}, foreground, fg_ratio_thr=hole_ratio
    )
    id_by_prediction = {
        int(item["prediction_index"]): item.get("component_id")
        for item in assignments
        if item.get("component_id") is not None
    }
    component_masks: dict[int, torch.Tensor] = {}
    kept_boxes, kept_classes = [], []
    for index, mask in cleaned.items():
        component_id = id_by_prediction.get(int(index))
        if component_id is None:
            continue
        component_id = int(component_id)
        component_masks[component_id] = component_masks.get(component_id, torch.zeros_like(mask)) | mask
        kept_boxes.append(boxes[index])
        kept_classes.append(component_id)
    return (
        component_masks,
        torch.stack(kept_boxes) if kept_boxes else None,
        torch.tensor(kept_classes, dtype=torch.long) if kept_classes else None,
    )


def process_record(model: YOLO, record: dict[str, Any], templates: dict[str, Any], fields_dir: Path | None, args: argparse.Namespace):
    glyph = str(record.get("glyph_name", ""))
    image = render_glyph_image(record["glyph_path"], args.resolution)
    result = model([image], device=args.device, verbose=False)[0]
    predictions = extract_predictions(result)
    glyph_template = templates.get("glyphs", {}).get(glyph)
    slots = [slot for slot in (glyph_template or {}).get("slots", []) if slot.get("center") is not None]
    fields = load_glyph_fields(fields_dir, glyph) if fields_dir is not None else None
    auxiliary = None
    if fields is not None and slots:
        auxiliary = field_costs_for_slots(
            [item["polygon"] for item in predictions], slots, fields,
            resolution=args.field_resolution, target_frac=args.field_target_frac, eps=args.field_eps,
        )
    assignments = assign_predictions(
        predictions, glyph_template, auxiliary_costs=auxiliary,
        auxiliary_weight=args.field_weight if auxiliary is not None else 0.0,
    )
    component_masks, boxes, classes = build_component_inputs(
        result, image, assignments, args.resolution, args.yolo_hole_fg_ratio_thr
    )
    if not component_masks and (boxes is None or classes is None or len(classes) == 0):
        component_ids = (glyph_template or {}).get("component_ids", [])
        if not component_ids:
            raise RuntimeError("no_component_masks_or_boxes")
        paths = {str(int(component_ids[0])): record["glyph_path"]}
    else:
        if not component_masks:
            component_masks = {
                int(value): torch.zeros((args.resolution, args.resolution), dtype=torch.bool)
                for value in classes.tolist()
            }
        _, paths = classify_key_points(
            get_outline_info(record["glyph_path"]), component_masks,
            filtered_boxes=boxes, filtered_classes=classes, resolution=args.resolution,
            original_ray_offset=args.original_ray_offset,
            original_ray_min_vote=args.original_ray_min_vote,
            original_ray_curve_steps=args.original_ray_curve_steps,
            fill_use_mask_overlap=args.fill_use_mask_overlap,
            fill_segment_thickness=args.fill_segment_thickness,
            fill_segment_min_overlap=args.fill_segment_min_overlap,
            fill_segment_min_gap=args.fill_segment_min_gap,
            fill_segment_curve_steps=args.fill_segment_curve_steps,
            fill_use_box=not args.no_fill_box,
            fill_use_nearest=not args.no_fill_nearest,
            nearest_max_dist=args.nearest_max_dist,
        )
    output = dict(record)
    output["svg_paths"] = paths
    output["yolo_new_assignments"] = assignments
    output["error"] = None
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--templates", default=str(YOLO_NEW_ROOT / "data/component_single/templates.json"))
    parser.add_argument("--prob-fields-dir", default=str(YOLO_NEW_ROOT / "prob_fields" / "fields"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=-1)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--field-resolution", type=int, default=512)
    parser.add_argument("--field-target-frac", type=float, default=0.9)
    parser.add_argument("--field-eps", type=float, default=1e-2)
    parser.add_argument("--field-weight", type=float, default=0.45)
    parser.add_argument("--yolo-hole-fg-ratio-thr", type=float, default=0.6)
    parser.add_argument("--original-ray-offset", type=float, default=2.0)
    parser.add_argument("--original-ray-min-vote", type=float, default=0.50)
    parser.add_argument("--original-ray-curve-steps", type=int, default=4)
    parser.add_argument("--fill-use-mask-overlap", action="store_true")
    parser.add_argument("--fill-segment-thickness", type=int, default=10)
    parser.add_argument("--fill-segment-min-overlap", type=float, default=0.12)
    parser.add_argument("--fill-segment-min-gap", type=float, default=0.03)
    parser.add_argument("--fill-segment-curve-steps", type=int, default=12)
    parser.add_argument("--no-fill-box", action="store_true")
    parser.add_argument("--no-fill-nearest", action="store_true")
    parser.add_argument("--nearest-max-dist", type=float, default=96.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    templates = load_templates(args.templates)
    dataset = load_dataset("json", data_files=args.input_jsonl)["train"]
    start = max(0, args.start_idx)
    end = len(dataset) if args.end_idx < 0 else min(args.end_idx, len(dataset))
    if start >= end:
        raise ValueError(f"Invalid range [{start}, {end}) for {len(dataset)} records")
    model = YOLO(args.model, task="segment")
    fields_dir = Path(args.prob_fields_dir) if args.prob_fields_dir else None
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for index in tqdm(range(start, end), desc="yolo_new + font_segment"):
            record = dict(dataset[index])
            record["original_idx"] = index
            try:
                output = process_record(model, record, templates, fields_dir, args)
            except Exception as exc:
                output = dict(record)
                output["svg_paths"] = {}
                output["yolo_new_assignments"] = []
                output["error"] = f"{type(exc).__name__}: {exc}"
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
