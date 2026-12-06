"""Check both heavy entrypoints and the tokenizer without loading model weights.

python tests/smoke_runtime.py --checkpoint /path/to/checkpoint
"""
import argparse
import json
from pathlib import Path
from font_components.splitting import backend
from font_components.tokenizer import load_verified_processor
from font_components.generation import prepare_sample
from transformers import AutoImageProcessor
from PIL import Image
import tempfile

p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--vision-processor',required=True)
args=p.parse_args()
b=backend();assert b.classify_key_points is not None
processor=load_verified_processor(args.checkpoint)
vision=AutoImageProcessor.from_pretrained(args.vision_processor,local_files_only=True)
with tempfile.TemporaryDirectory() as directory:
 image=Path(directory)/'blank.png';Image.new('RGB',(512,512),'white').save(image)
 sample=prepare_sample(processor,vision,image,[image]*10)
 assert sample['svg_position']==sample['image_position']+578
 assert sample['target_pixel_mask'].sum().item()==576
 print(json.dumps(dict(status='passed',tokenizer_checked=True,prompt_tokens=sample['image_position']+1,
                      suffix_tokens=sample['svg_position']-(sample['image_position']+576),target_svg_required=False)))
