"""Separate mask inference and original-curve vector assignment interfaces."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def backend():
    sys.path.insert(0,str(ROOT/'vendor/font_segment/yolo_new'))
    import segment_jsonl
    return segment_jsonl


def save_record(handle, record):
    handle.write(json.dumps(record,ensure_ascii=False)+'\n');handle.flush()


def segment(input_jsonl,output,model_path,device='cuda:0',templates=None,fields=None,confidence=.25):
    b=backend()
    from ultralytics import YOLO
    if not Path(model_path).is_file():raise FileNotFoundError('Supply segmentation weights via --model')
    templates=Path(templates) if templates else ROOT/'vendor/yolo_new/data/component_single/templates.json'
    if fields and not Path(fields).is_dir():raise FileNotFoundError(fields)
    model=YOLO(str(model_path),task='segment')
    templates=b.load_templates(templates)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with open(input_jsonl) as source,(output/'masks.jsonl').open('w') as dest:
        for index,line in enumerate(source):
            record=json.loads(line);row=dict(record,index=index)
            try:
                glyph=record['glyph_name'];template=templates.get('glyphs',{}).get(glyph)
                if not template:raise ValueError(f'No component template for {glyph}')
                image=b.render_glyph_image(record['glyph_path'],512)
                prediction=model([image],device=device,conf=confidence,verbose=False)[0]
                features=b.extract_predictions(prediction)
                slots=[s for s in template.get('slots',[]) if s.get('center') is not None]
                glyph_fields=b.load_glyph_fields(Path(fields),glyph) if fields else None
                costs=b.field_costs_for_slots([p['polygon'] for p in features],slots,glyph_fields,resolution=512,target_frac=.9,eps=.01) if glyph_fields is not None and slots else None
                assignments=b.assign_predictions(features,template,auxiliary_costs=costs,auxiliary_weight=.45 if costs is not None else 0.)
                masks,boxes,classes=b.build_component_inputs(prediction,image,assignments,512,.6)
                if not masks:raise ValueError('No matched component masks; no silent whole-glyph fallback')
                directory=output/f'{index:06d}';directory.mkdir()
                files={}
                for cid,mask in masks.items():
                    file=directory/f'component_{cid}.png'
                    Image.fromarray(mask.numpy().astype('uint8')*255).save(file)
                    files[str(cid)]=str(file.relative_to(output))
                image.save(directory/'input.png')
                row.update(mask_files=files,boxes=boxes.tolist() if boxes is not None else [],
                    classes=classes.tolist() if classes is not None else [],assignments=assignments,
                    expected_component_ids=list(map(str,template.get('component_ids',[]))),error=None)
            except Exception as exc:row['error']=f'{type(exc).__name__}: {exc}'
            save_record(dest,row)


def vectorize(mask_jsonl,output):
    b=backend()
    import torch
    from .normalization import normalize_path
    from .path_order import normalize_svg_with_order
    from .fonts import svg_document
    import cairosvg
    mask_jsonl=Path(mask_jsonl);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with mask_jsonl.open() as source,(output/'components.jsonl').open('w') as dest:
        for index,line in enumerate(source):
            row=json.loads(line)
            try:
                if row.get('error'):raise ValueError(row['error'])
                masks={int(cid):torch.from_numpy(np.asarray(Image.open(mask_jsonl.parent/path).convert('L'))>127) for cid,path in row['mask_files'].items()}
                if any(tuple(mask.shape)!=(512,512) for mask in masks.values()):raise ValueError('Masks must be 512x512')
                boxes=torch.tensor(row['boxes'],dtype=torch.float32) if row['boxes'] else None
                classes=torch.tensor(row['classes'],dtype=torch.long) if row['classes'] else None
                _,paths=b.classify_key_points(b.get_outline_info(row['glyph_path']),masks,filtered_boxes=boxes,filtered_classes=classes,resolution=512,
                    original_ray_offset=2.,original_ray_min_vote=.5,original_ray_curve_steps=4,
                    fill_use_mask_overlap=False,fill_segment_thickness=10,fill_segment_min_overlap=.12,fill_segment_min_gap=.03,
                    fill_segment_curve_steps=12,fill_use_box=True,fill_use_nearest=True,nearest_max_dist=96.)
                paths={str(k):v for k,v in paths.items()}
                expected=set(row['expected_component_ids'])
                if set(paths)!=expected:raise ValueError(f'Incomplete components: expected {sorted(expected)}, got {sorted(paths)}')
                row['svg_paths']=paths
                row['norm_svg_paths']={cid:normalize_path(path,normalize_svg_with_order,quantize=True)[0] for cid,path in paths.items()}
                directory=output/f'{index:06d}';directory.mkdir()
                for cid,path in row['norm_svg_paths'].items():
                    svg=svg_document(path);(directory/f'{cid}.svg').write_text(svg)
                    cairosvg.svg2png(bytestring=svg.encode(),write_to=str(directory/f'{cid}.png'),background_color='white')
                row['error']=None
            except Exception as exc:row['error']=f'{type(exc).__name__}: {exc}'
            save_record(dest,row)
