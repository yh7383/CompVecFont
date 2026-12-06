"""Directory-only image + component SVG generation; no training JSONL or GT."""
import json
from pathlib import Path
import random
import re
from io import BytesIO
import numpy as np
from PIL import Image
import torch
from transformers import AutoConfig,AutoImageProcessor,AutoModelForCausalLM
from .tokenizer import load_verified_processor,token_id
from . import decoding


def validate_svg(text):
    from .normalization import parse
    parts=decoding.extract_component_paths(text)
    if not parts:raise ValueError('Empty SVG prediction')
    if text.count('<component>')!=text.count('</component>'):raise ValueError('Unbalanced component tags')
    if '</generated SVG>' not in text:raise ValueError('SVG end tag missing')
    for cid,path in parts:
        if cid is None:raise ValueError('Missing component ID')
        contours=parse(path)
        if any(v<0 or v>511 for contour in contours for _,values in contour for v in values):raise ValueError('Coordinate outside 0..511')
    return parts


def svg_output(parts):
    colors=['#e63946','#457b9d','#2a9d8f','#f4a261','#7b2cbf','#118ab2']
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 511 511" width="511" height="511">'+''.join(
        f'<path data-component-id="{cid}" d="{path}" fill="{colors[i%len(colors)]}" fill-opacity=".5"/>' for i,(cid,path) in enumerate(parts))+'</svg>'


def prepare_sample(processor,vision_processor,content_path,references):
    conversation=[dict(role='User',content='<content><image_placeholder></content>\n<style><image_placeholder></style>\nHelp me generate glyph images and SVG codes that blend content and style.\n<image and component-SVG>'),
                  dict(role='Assistant',content='<generated image></generated image><generated SVG>')]
    # Only a blank image placeholder is supplied. No target SVG or target image.
    inputs=processor(conversations=conversation,images=[Image.new('RGB',(384,384),'white')],force_batchify=False)
    ids=inputs.input_ids.reshape(-1)
    tokenizer=processor.tokenizer
    def position(tag):
        matches=(ids==token_id(tokenizer,tag)).nonzero(as_tuple=True)[0]
        if matches.numel()!=1:raise ValueError(f'Expected one {tag}')
        return matches.item()
    masks={}
    for name,start,end in [('content_mask','<content>','</content>'),('style_mask','<style>','</style>')]:
        mask=torch.zeros_like(ids,dtype=torch.bool);a,b=position(start),position(end)
        mask[a+1:b]=ids[a+1:b]==processor.image_id
        if mask.sum()!=processor.num_image_tokens:raise ValueError(f'Unexpected slots {name}')
        masks[name]=mask
    a,b=position('<generated image>'),position('</generated image>')
    mask=torch.zeros_like(ids,dtype=torch.bool);mask[a+1:b]=True
    if mask.sum()!=576:raise ValueError('Expected 576 target image slots')
    def image(path):
        with Image.open(path) as img:return img.convert('RGB')
    return dict(ids=ids,image_position=a,svg_position=position('<generated SVG>'),target_pixel_mask=mask,**masks,
                content=vision_processor(images=[image(content_path)],return_tensors='pt')['pixel_values'],
                style=vision_processor(images=[image(p) for p in references],return_tensors='pt')['pixel_values'].unsqueeze(0))


@torch.inference_mode()
def infer(model,sample,settings,tokenizer):
    device=next(model.parameters()).device;dtype=next(model.style_encoder.parameters()).dtype
    ids=sample['ids'].unsqueeze(0).to(device)
    content,style=sample['content'].to(device,dtype),sample['style'].to(device,dtype)
    prompt=model.prepare_prompt_embeds(input_ids=ids[:,:sample['image_position']+1],content_pixel_values=content,style_pixel_values=style)
    if not torch.isfinite(prompt).all():raise FloatingPointError('Nonfinite prompt embeddings')
    image_tokens,cache,last=decoding.generate_image_tokens_with_cache(model,prompt,image_token_num=576,parallel_size=1,
        temperature=settings['temperature'],top_k=settings['top_k'])
    # Prefill two suffix tags directly. No GT target or duplicate encoder pass.
    suffix=ids[:,sample['image_position']+1+576:sample['svg_position']+1]
    outputs=model.language_model(input_ids=suffix,past_key_values=cache,use_cache=True,return_dict=True)
    svg_tokens=decoding.generate_svg_tokens_from_cache_beam(model,outputs.past_key_values,outputs.logits[:,-1,:],
        max_new_tokens=settings['max_svg_tokens'],stop_token_id=tokenizer.eos_token_id,
        beam_size=settings['beam'],length_penalty=settings['length_penalty'])
    return image_tokens,svg_tokens


def generate(config_path):
    config_path=Path(config_path).resolve();cfg=json.loads(config_path.read_text())
    def path(name):
        value=Path(cfg[name]);return value if value.is_absolute() else config_path.parent/value
    checkpoint,vision=path('checkpoint'),path('vision_processor')
    if not checkpoint.is_dir() or not vision.is_dir():raise FileNotFoundError('Supply local checkpoint and SigLIP processor directories')
    settings=dict(temperature=.7,top_k=5,beam=1,length_penalty=.7,max_svg_tokens=3072,seed=41,references=10,dtype='float32',device='cuda:0')
    settings.update(cfg.get('generation',{}))
    if settings['temperature']<=0 or settings['top_k']<1 or settings['beam']<1 or settings['references']<1:raise ValueError('Invalid sampling settings')
    content_dir,style_dir,out=path('content_dir'),path('style_dir'),path('output_dir')
    characters=cfg['characters']
    if not isinstance(characters,list) or any(not isinstance(c,str) or len(c)!=1 or c in '/\\' for c in characters):raise ValueError('characters must be a list of safe single characters')
    plans=[]
    for i,char in enumerate(dict.fromkeys(characters)):
        target=content_dir/f'{char}.png'
        if not target.is_file():raise FileNotFoundError(target)
        candidates=sorted(p for p in style_dir.glob('*.png') if p.stem!=char)
        if len(candidates)<settings['references']:raise ValueError(f'Need {settings["references"]} other style images excluding {char}')
        refs=random.Random(settings['seed']+i).sample(candidates,settings['references'])
        plans.append((char,target,refs))
    out.mkdir(parents=True,exist_ok=False)
    (out/'resolved_config.json').write_text(json.dumps(dict(configuration=cfg,generation=settings),ensure_ascii=False,indent=2))
    processor=load_verified_processor(str(checkpoint))
    vision_processor=AutoImageProcessor.from_pretrained(str(vision),local_files_only=True)
    model_cfg=AutoConfig.from_pretrained(str(checkpoint),local_files_only=True)
    # Remove saved machine-specific paths. All encoder weights come from the
    # complete checkpoint; only SigLIP architecture config is needed here.
    model_cfg.content_encoder=model_cfg.style_encoder=str(vision)
    model=AutoModelForCausalLM.from_pretrained(str(checkpoint),config=model_cfg,local_files_only=True,
        torch_dtype=getattr(torch,settings['dtype'])).to(settings['device']).eval()
    import cairosvg
    with (out/'results.jsonl').open('w') as report:
        for i,(char,target,refs) in enumerate(plans):
            sample_dir=out/f'U{ord(char):04X}';sample_dir.mkdir()
            row=dict(character=char,references=[p.name for p in refs],seed=settings['seed']+i)
            try:
                torch.manual_seed(row['seed']);np.random.seed(row['seed']);random.seed(row['seed'])
                sample=prepare_sample(processor,vision_processor,target,refs)
                image_tokens,svg_tokens=infer(model,sample,settings,processor.tokenizer)
                text=processor.tokenizer.decode(svg_tokens[0],skip_special_tokens=False)
                (sample_dir/'tokens.txt').write_text(text)
                Image.fromarray(decoding.decode_image_tokens(model,image_tokens)[0]).save(sample_dir/'image.png')
                if processor.tokenizer.eos_token_id not in svg_tokens[0].tolist():raise ValueError('SVG generation reached length limit without EOS')
                parts=validate_svg(text);svg=svg_output(parts)
                (sample_dir/'components.svg').write_text(svg)
                cairosvg.svg2png(bytestring=svg.encode(),write_to=str(sample_dir/'components.png'),background_color='white')
                row.update(error=None,component_ids=[cid for cid,_ in parts],directory=sample_dir.name)
            except Exception as exc:row['error']=f'{type(exc).__name__}: {exc}'
            report.write(json.dumps(row,ensure_ascii=False)+'\n');report.flush()
            print(json.dumps(row,ensure_ascii=False),flush=True)
