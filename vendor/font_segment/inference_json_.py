#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch inference: original-first segmentation, then fill missing strokes.

Order:
  1. Original ray/mask segmentation from utils_.py.
  2. Original get_component_outlines() + get_closed_outlines().
  3. Only for strokes still unsegmented, fill by YOLO boxes / nearest.
  4. Final output uses original SVG L/C curves.

Example:
python inference_json_debug.py   --model ./last.pt   --inference-jsonl ./train_1200.jsonl   --output ./output.jsonl   --preview-dir ./preview_debug   --save-yolo-mask-preview
"""

import argparse
import io
import json
import os
from pathlib import Path

import cairosvg
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image, ImageDraw
from tqdm import tqdm
from ultralytics import YOLO

from utils_debug import get_outline_info, classify_key_points


def resize_mask(masks_data, resolution=512):
    if masks_data.dim() == 3:
        masks_data = masks_data.unsqueeze(1)

    resized = F.interpolate(
        masks_data.float(),
        size=(resolution, resolution),
        mode="bilinear",
        align_corners=False,
    )
    return resized.squeeze(1) > 0.5


def render_glyph_image(glyph_path, resolution=512):
    svg = (
        f'<svg width="{resolution}" height="{resolution}" '
        f'viewBox="0 0 {resolution} {resolution}" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<path d="{glyph_path}" fill="black" stroke="black" stroke-width="1"/>'
        f'</svg>'
    )
    png = cairosvg.svg2png(
        bytestring=svg.encode("utf-8"),
        output_width=resolution,
        output_height=resolution,
        background_color="white",
    )
    return Image.open(io.BytesIO(png)).convert("RGB")


def get_glyph_foreground_mask(glyph_img, threshold=200):
    gray = np.array(glyph_img.convert("L"))
    return torch.from_numpy(gray < threshold)


def remove_hole_masks_by_fg_ratio(instance_masks,
                                  instance_classes,
                                  glyph_fg_mask,
                                  fg_ratio_thr=0.6):
    """
    Detect YOLO instance masks that are likely holes/background by foreground overlap.

    Important:
      We only remove the hole instance itself from the instance mask set.
      We DO NOT subtract/carve the hole region from other stroke/component masks.
      This keeps other component masks spatially intact for later ray sampling.
    """
    cleaned = {k: v.clone() for k, v in instance_masks.items()}
    hole_ids = set()

    for inst_id, mask in instance_masks.items():
        area = int(mask.sum().item())
        if area <= 0:
            continue

        fg_ratio = float((mask & glyph_fg_mask).sum().item() / max(1, area))
        if fg_ratio < float(fg_ratio_thr):
            hole_ids.add(inst_id)

    # Only drop the hole/background instances themselves.
    # Do not do: cleaned[inst_id] = cleaned[inst_id] & (~hole_mask)
    for hole_id in hole_ids:
        hole_mask = instance_masks[hole_id]
        for inst_id in list(cleaned.keys()):
            if inst_id == hole_id:
                continue
            cleaned[inst_id] = cleaned[inst_id] & (~hole_mask)

    for hole_id in hole_ids:
        cleaned.pop(hole_id, None)

    return cleaned, hole_ids




def _debug_component_color(component_id):
    """
    Stable RGB color for visualizing YOLO component masks.
    """
    cid = int(component_id)
    x = (cid * 2654435761) & 0xFFFFFFFF
    r = 64 + ((x >> 16) & 0xBF)
    g = 64 + ((x >> 8) & 0xBF)
    b = 64 + (x & 0xBF)
    return int(r), int(g), int(b)


def visualize_yolo_masks_after_hole_filter(result,
                                           glyph_img,
                                           save_path,
                                           resolution=512,
                                           yolo_hole_fg_ratio_thr=0.6,
                                           alpha=0.45):
    """
    Save a debug PNG for YOLO masks after hole/background filtering.

    What this visualizes:
      1. YOLO instance masks are resized to resolution x resolution.
      2. Masks whose foreground-overlap ratio is below yolo_hole_fg_ratio_thr
         are treated as hole/background instances and removed.
      3. The remaining instance masks are merged by YOLO class id.
      4. The merged component masks are overlaid on the rendered glyph image.

    Note:
      This function follows the current no-hole-carving behavior:
      hole/background instances are removed, but their regions are NOT
      subtracted from other component masks.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if (
        result.masks is None
        or result.boxes is None
        or result.boxes.cls.shape[0] == 0
    ):
        canvas = glyph_img.resize((resolution, resolution)).convert("RGB")
        canvas.save(save_path)
        return {}

    masks = resize_mask(result.masks.data, resolution=resolution)

    instance_masks = {}
    instance_classes = {}

    for i in range(result.boxes.cls.shape[0]):
        instance_masks[i] = masks[i].detach().cpu().bool()
        instance_classes[i] = int(result.boxes.cls[i].item())

    glyph_fg_mask = get_glyph_foreground_mask(glyph_img).cpu().bool()

    cleaned_instance_masks, hole_ids = remove_hole_masks_by_fg_ratio(
        instance_masks,
        instance_classes,
        glyph_fg_mask,
        fg_ratio_thr=yolo_hole_fg_ratio_thr,
    )

    component_masks = {}
    for inst_id, mask in cleaned_instance_masks.items():
        cls_id = int(instance_classes[inst_id])
        if cls_id in component_masks:
            component_masks[cls_id] = component_masks[cls_id] | mask
        else:
            component_masks[cls_id] = mask.clone()

    base = glyph_img.resize((resolution, resolution)).convert("RGBA")
    overlay = Image.new("RGBA", (resolution, resolution), (0, 0, 0, 0))

    for cls_id, mask in component_masks.items():
        mask_np = mask.detach().cpu().numpy().astype(bool)
        color = _debug_component_color(cls_id)
        rgba = np.zeros((resolution, resolution, 4), dtype=np.uint8)
        rgba[..., 0] = color[0]
        rgba[..., 1] = color[1]
        rgba[..., 2] = color[2]
        rgba[..., 3] = (mask_np.astype(np.uint8) * int(255 * alpha))
        overlay = Image.alpha_composite(overlay, Image.fromarray(rgba, mode="RGBA"))

    preview = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(preview)

    # Draw filtered boxes/classes when available, so the preview is easier to inspect.
    if result.boxes is not None and result.boxes.xyxy is not None:
        xyxy = result.boxes.xyxy.detach().cpu()
        classes = result.boxes.cls.detach().cpu().long()

        for i in range(len(classes)):
            cls_id = int(classes[i].item())
            color = _debug_component_color(cls_id)
            x1, y1, x2, y2 = [float(v) for v in xyxy[i].tolist()]
            width = 1 if i in hole_ids else 2
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            label = f"cls={cls_id}"
            if i in hole_ids:
                label += " hole"
            draw.text((x1 + 2, y1 + 2), label, fill=color)

    preview.save(save_path)

    return {
        "save_path": str(save_path),
        "component_ids": sorted([int(k) for k in component_masks.keys()]),
        "hole_instance_ids": sorted([int(k) for k in hole_ids]),
    }


def get_component_masks_from_result(result,
                                    glyph_img,
                                    resolution=512,
                                    yolo_hole_fg_ratio_thr=0.6):
    if (
        result.masks is None
        or result.boxes is None
        or result.boxes.cls.shape[0] == 0
    ):
        return {}

    masks = resize_mask(result.masks.data, resolution=resolution)

    instance_masks = {}
    instance_classes = {}

    for i in range(result.boxes.cls.shape[0]):
        instance_masks[i] = masks[i].detach().cpu().bool()
        instance_classes[i] = int(result.boxes.cls[i].item())

    glyph_fg_mask = get_glyph_foreground_mask(glyph_img).cpu().bool()

    cleaned_instance_masks, _ = remove_hole_masks_by_fg_ratio(
        instance_masks,
        instance_classes,
        glyph_fg_mask,
        fg_ratio_thr=yolo_hole_fg_ratio_thr,
    )

    component_masks = {}
    for inst_id, mask in cleaned_instance_masks.items():
        cls_id = int(instance_classes[inst_id])
        if cls_id in component_masks:
            component_masks[cls_id] = component_masks[cls_id] | mask
        else:
            component_masks[cls_id] = mask.clone()

    return component_masks


def filter_contained_boxes_xyxy_classes(xyxy, classes):
    if xyxy is None or classes is None or len(xyxy) == 0:
        return xyxy, classes

    keep_indices = []
    unique_classes = torch.unique(classes)

    for cls in unique_classes:
        idxs = (classes == cls).nonzero(as_tuple=True)[0]
        curr_boxes = xyxy[idxs]

        for i in range(len(idxs)):
            box_a = curr_boxes[i]
            is_contained = False

            for j in range(len(idxs)):
                if i == j:
                    continue

                box_b = curr_boxes[j]

                if (
                    box_a[0] >= box_b[0]
                    and box_a[1] >= box_b[1]
                    and box_a[2] <= box_b[2]
                    and box_a[3] <= box_b[3]
                ):
                    if not (torch.equal(box_a, box_b) and i > j):
                        is_contained = True
                        break

            if not is_contained:
                keep_indices.append(int(idxs[i].item()))

    if not keep_indices:
        return xyxy, classes

    return xyxy[keep_indices], classes[keep_indices]


def get_filtered_boxes_and_classes(result, filter_contained=True):
    if (
        result.boxes is None
        or result.boxes.cls is None
        or result.boxes.xyxy is None
        or result.boxes.cls.shape[0] == 0
    ):
        return None, None

    xyxy = result.boxes.xyxy.detach().cpu()
    classes = result.boxes.cls.detach().cpu().long()

    if filter_contained:
        xyxy, classes = filter_contained_boxes_xyxy_classes(xyxy, classes)

    return xyxy, classes



# ─────────────────────────────────────────────────────────────────────────────
# Bad-L1 helpers
# ─────────────────────────────────────────────────────────────────────────────

def _svg_to_binary_mask(svg_code, resolution=512, threshold=128):
    png = cairosvg.svg2png(
        bytestring=svg_code.encode("utf-8"),
        output_width=resolution,
        output_height=resolution,
        background_color="white",
    )
    gray = np.array(Image.open(io.BytesIO(png)).convert("L"))
    return gray < threshold


def _render_glyph_path_mask(glyph_path, resolution=512):
    svg = (
        f'<svg width="{resolution}" height="{resolution}" '
        f'viewBox="0 0 {resolution} {resolution}" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<path d="{glyph_path}" fill="black" '
        f'fill-rule="evenodd" clip-rule="evenodd"/>'
        f'</svg>'
    )
    return _svg_to_binary_mask(svg, resolution=resolution)


def _normalize_svg_path_entry(entry):
    if isinstance(entry, dict):
        return entry.get("d", ""), entry.get("fill_rule", "evenodd")
    return str(entry), "evenodd"


def _render_svg_paths_mask(svg_paths, resolution=512):
    svg = (
        f'<svg width="{resolution}" height="{resolution}" '
        f'viewBox="0 0 {resolution} {resolution}" '
        f'xmlns="http://www.w3.org/2000/svg">'
    )

    for _, entry in svg_paths.items():
        d, fill_rule = _normalize_svg_path_entry(entry)
        if not d:
            continue
        svg += (
            f'<path d="{d}" fill="black" '
            f'fill-rule="{fill_rule}" clip-rule="{fill_rule}"/>'
        )

    svg += "</svg>"
    return _svg_to_binary_mask(svg, resolution=resolution)


def compute_glyph_svg_l1(glyph_path, svg_paths, resolution=512):
    glyph_mask = _render_glyph_path_mask(glyph_path, resolution=resolution)
    pred_mask = _render_svg_paths_mask(svg_paths, resolution=resolution)

    diff = np.logical_xor(glyph_mask, pred_mask)
    l1_pixels = int(diff.sum())
    l1_ratio = float(l1_pixels / diff.size)
    return l1_pixels, l1_ratio

def write_error(fout, data, error_message, idx=None):
    out = dict(data)
    if idx is not None:
        out["original_idx"] = int(idx)
    out["svg_paths"] = {}
    out["error"] = error_message
    fout.write(json.dumps(out, ensure_ascii=False) + "\n")


def process_one_item(data, glyph_img, result, args, idx=None):
    glyph_path = data["glyph_path"]

    # --- 1. 获取组件 Mask 和 Filtered Boxes ---
    component_masks = get_component_masks_from_result(
        result,
        glyph_img,
        resolution=args.resolution,
        yolo_hole_fg_ratio_thr=args.yolo_hole_fg_ratio_thr,
    )
    if not component_masks:
        raise RuntimeError("no_component_masks")

    filtered_boxes, filtered_classes = get_filtered_boxes_and_classes(
        result,
        filter_contained=(not args.no_filter_contained_boxes),
    )

    outline_info = get_outline_info(glyph_path)

    # --- 2. 第一遍：正常启发式算法闭合 ---
    svg_code, svg_paths = classify_key_points(
        outline_info,
        component_masks,
        filtered_boxes=filtered_boxes,
        filtered_classes=filtered_classes,
        glyph_templates=None,
        resolution=args.resolution,
        original_ray_offset=args.original_ray_offset,
        original_ray_min_vote=args.original_ray_min_vote,
        original_ray_curve_steps=args.original_ray_curve_steps,
        fill_use_mask_overlap=args.fill_use_mask_overlap,
        fill_segment_thickness=args.fill_segment_thickness,
        fill_segment_min_overlap=args.fill_segment_min_overlap,
        fill_segment_min_gap=args.fill_segment_min_gap,
        fill_segment_curve_steps=args.fill_segment_curve_steps,
        fill_use_box=(not args.no_fill_box),
        fill_use_template_box=False,
        fill_use_nearest=(not args.no_fill_nearest),
        nearest_max_dist=args.nearest_max_dist,
        debug=args.debug_assign,
        use_exhaustive=False  # 第一遍不使用全排列剪枝
    )

    l1_pixels, l1_ratio = compute_glyph_svg_l1(
        glyph_path,
        svg_paths,
        resolution=args.resolution,
    )

    # --- 3. 第二遍（Fallback）：如果 L1 Loss 过高，使用穷举+不交叉剪枝算法重试 ---
    if l1_ratio > 0.005:
        # 必须重新解析一遍 outline_info，因为第一次分类时原来的 outline_info 已经被原地修改污染了
        outline_info_retry = get_outline_info(glyph_path)
        
        svg_code, svg_paths = classify_key_points(
            outline_info_retry,
            component_masks,
            filtered_boxes=filtered_boxes,
            filtered_classes=filtered_classes,
            glyph_templates=None,
            resolution=args.resolution,
            original_ray_offset=args.original_ray_offset,
            original_ray_min_vote=args.original_ray_min_vote,
            original_ray_curve_steps=args.original_ray_curve_steps,
            fill_use_mask_overlap=args.fill_use_mask_overlap,
            fill_segment_thickness=args.fill_segment_thickness,
            fill_segment_min_overlap=args.fill_segment_min_overlap,
            fill_segment_min_gap=args.fill_segment_min_gap,
            fill_segment_curve_steps=args.fill_segment_curve_steps,
            fill_use_box=(not args.no_fill_box),
            fill_use_template_box=False,
            fill_use_nearest=(not args.no_fill_nearest),
            nearest_max_dist=args.nearest_max_dist,
            debug=args.debug_assign,
            use_exhaustive=True  # 启用穷举剪枝闭合
        )
        
        # 使用 Fallback 结果重新计算最终 L1 ratio 
        l1_pixels, l1_ratio = compute_glyph_svg_l1(
            glyph_path,
            svg_paths,
            resolution=args.resolution,
        )

    # --- 4. 组装输出 ---
    out = dict(data)
    if idx is not None:
        out["original_idx"] = int(idx)
    out["svg_paths"] = svg_paths
    out["error"] = None

    return out, svg_code, l1_pixels, l1_ratio

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="./last.pt")
    parser.add_argument("--inference-jsonl", type=str, default="./train_1200.jsonl")
    parser.add_argument("--cache-dir", type=str, default="./cache")

    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=1000,
                        help="Exclusive end index. Use -1 for dataset length.")
    parser.add_argument("--batch-size", type=int, default=16)

    parser.add_argument("--output", type=str, default="output_original_first_fill.jsonl")
    parser.add_argument("--bad-l1", type=str, default="bad_l1_original_first_fill.jsonl",
                        help="Save only samples whose L1 ratio is above --l1-threshold to this JSONL. Use empty string to disable.")
    parser.add_argument("--l1-threshold", type=float, default=0.005,
                        help="Threshold for writing a sample into --bad-l1.")
    parser.add_argument("--no-bad-l1", action="store_true",
                        help="Disable Bad-L1 JSONL writing.")
    parser.add_argument("--preview-dir", type=str, default="./preview_pngs")
    parser.add_argument("--save-preview-every", type=int, default=1)

    parser.add_argument("--save-yolo-mask-preview", action="store_true",
                        help="Save debug PNGs that visualize YOLO component masks after hole/background filtering.")
    parser.add_argument("--yolo-mask-preview-dir", type=str, default="",
                        help="Directory for --save-yolo-mask-preview. Defaults to <preview-dir>/yolo_masks_after_hole_filter.")

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu", type=str, default=5)
    parser.add_argument("--resolution", type=int, default=512)

    parser.add_argument("--yolo-hole-fg-ratio-thr", type=float, default=0.6)
    parser.add_argument("--no-filter-contained-boxes", action="store_true")

    # Stage 1: original utils_.py ray behavior.
    parser.add_argument("--original-ray-offset", type=float, default=2.0)
    parser.add_argument("--original-ray-min-vote", type=float, default=0.50)
    parser.add_argument("--original-ray-curve-steps", type=int, default=4)

    # Stage 2: fill only still-missing strokes.
    parser.add_argument("--fill-use-mask-overlap", action="store_true",
                        help="Optional: use mask-overlap only for strokes still missing after original closure.")
    parser.add_argument("--fill-segment-thickness", type=int, default=10)
    parser.add_argument("--fill-segment-min-overlap", type=float, default=0.12)
    parser.add_argument("--fill-segment-min-gap", type=float, default=0.03)
    parser.add_argument("--fill-segment-curve-steps", type=int, default=12)

    parser.add_argument("--no-fill-box", action="store_true",
                        help="Disable YOLO box fill for missing strokes.")
    parser.add_argument("--no-fill-nearest", action="store_true",
                        help="Disable nearest fill for missing strokes.")
    parser.add_argument("--nearest-max-dist", type=float, default=96.0,
                        help="Max nearest distance. <=0 means unlimited.")

    parser.add_argument("--debug-assign", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    print("Current PID:", os.getpid())
    print("Loading model:", args.model)
    model = YOLO(args.model, task="segment")

    print("Loading dataset:", args.inference_jsonl)
    dataset = load_dataset(
        "json",
        data_files=args.inference_jsonl,
        cache_dir=args.cache_dir,
    )["train"]

    n_total = len(dataset)
    start_idx = max(0, int(args.start_idx))
    end_idx = n_total if args.end_idx is None or int(args.end_idx) < 0 else min(int(args.end_idx), n_total)

    if start_idx >= end_idx:
        raise ValueError(f"Invalid range [{start_idx}, {end_idx}), dataset length={n_total}")

    if args.preview_dir:
        Path(args.preview_dir).mkdir(parents=True, exist_ok=True)

    if args.save_yolo_mask_preview:
        if args.yolo_mask_preview_dir:
            yolo_mask_preview_dir = Path(args.yolo_mask_preview_dir)
        else:
            base_preview_dir = Path(args.preview_dir) if args.preview_dir else Path("./preview_pngs")
            yolo_mask_preview_dir = base_preview_dir / "yolo_masks_after_hole_filter"
        yolo_mask_preview_dir.mkdir(parents=True, exist_ok=True)
    else:
        yolo_mask_preview_dir = None

    print(f"Processing range: [{start_idx}, {end_idx})")
    print(f"Output: {args.output}")

    bad_l1_path = None if args.no_bad_l1 else (args.bad_l1 or None)
    bad_l1_fh = open(bad_l1_path, "w", encoding="utf-8") if bad_l1_path else None

    try:
        with open(args.output, "w", encoding="utf-8") as fout:
            for batch_start in tqdm(range(start_idx, end_idx, args.batch_size), desc="Inference"):
                batch_end = min(batch_start + args.batch_size, end_idx)

                batch_items = []
                batch_imgs = []

                for idx in range(batch_start, batch_end):
                    data = dict(dataset[idx])
                    try:
                        glyph_img = render_glyph_image(data["glyph_path"], resolution=args.resolution)
                    except Exception as e:
                        write_error(fout, data, f"render_error: {repr(e)}", idx=idx)
                        continue

                    batch_items.append((idx, data, glyph_img))
                    batch_imgs.append(glyph_img)

                if not batch_imgs:
                    continue

                try:
                    results = model(
                        batch_imgs,
                        batch=len(batch_imgs),
                        verbose=False,
                        device=args.device,
                    )
                except Exception as e:
                    for idx, data, glyph_img in batch_items:
                        write_error(fout, data, f"yolo_batch_error: {repr(e)}", idx=idx)
                    continue

                for local_i, result in enumerate(results):
                    idx, data, glyph_img = batch_items[local_i]
                    glyph_name = data.get("glyph_name", f"glyph_{idx}")

                    if yolo_mask_preview_dir is not None and ((idx - start_idx) % max(1, args.save_preview_every) == 0):
                        safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(glyph_name))
                        yolo_preview_path = yolo_mask_preview_dir / f"{idx}_{safe_name}_yolo_mask_after_hole_filter.png"
                        visualize_yolo_masks_after_hole_filter(
                            result,
                            glyph_img,
                            yolo_preview_path,
                            resolution=args.resolution,
                            yolo_hole_fg_ratio_thr=args.yolo_hole_fg_ratio_thr,
                        )

                    try:
                        out, svg_code, l1_pixels, l1_ratio = process_one_item(data, glyph_img, result, args, idx=idx)
                        fout.write(json.dumps(out, ensure_ascii=False) + "\n")

                        if bad_l1_fh is not None and l1_ratio > args.l1_threshold:
                            bad_item = dict(out)
                            bad_item["l1_pixels"] = int(l1_pixels)
                            bad_item["l1_ratio"] = float(l1_ratio)
                            bad_item["l1_threshold"] = float(args.l1_threshold)
                            bad_l1_fh.write(json.dumps(bad_item, ensure_ascii=False) + "\n")

                        if args.preview_dir and ((idx - start_idx) % max(1, args.save_preview_every) == 0):
                            safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(glyph_name))
                            svg_path = Path(args.preview_dir) / f"{idx}_{safe_name}.svg"
                            png_path = Path(args.preview_dir) / f"{idx}_{safe_name}.png"

                            svg_path.write_text(svg_code, encoding="utf-8")
                            cairosvg.svg2png(
                                bytestring=svg_code.encode("utf-8"),
                                write_to=str(png_path),
                                background_color="white",
                            )

                    except Exception as e:
                        write_error(fout, data, f"postprocess_error: {repr(e)}", idx=idx)

    finally:
        if bad_l1_fh is not None:
            bad_l1_fh.close()

    print("Done.")
    print("Saved:", args.output)
    if bad_l1_path:
        print("Bad L1 saved:", bad_l1_path, f"(threshold={args.l1_threshold})")
    if args.preview_dir:
        print("Preview saved to:", args.preview_dir)


if __name__ == "__main__":
    main()
