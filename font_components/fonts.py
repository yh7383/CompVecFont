"""Export aligned glyph PNG/SVG from TTF/OTF/TTC; no model required."""
from pathlib import Path
import json
from fontTools.ttLib import TTFont
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.qu2cuPen import Qu2CuPen
import cairosvg


def read_characters(path):
    text=Path(path).read_text(encoding='utf-8')
    chars=json.loads(text) if text.lstrip().startswith('[') else [c for c in text if not c.isspace()]
    if not chars or any(not isinstance(c,str) or len(c)!=1 or c in '/\\' for c in chars):
        raise ValueError('Characters must be a nonempty text file or JSON list of single characters')
    return list(dict.fromkeys(chars))


def svg_document(path, size=512):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}"><path d="{path}" fill="black" stroke="black" stroke-width="1"/></svg>'


def export_font(font_path, characters, output, font_index=0, padding=16):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    (output/'images').mkdir();(output/'svg').mkdir()
    if not 0<=padding<256:raise ValueError('padding must be in [0,256)')
    records=[];skipped=[]
    with TTFont(font_path,fontNumber=font_index) as font:
        glyphs=font.getGlyphSet(); cmap=font.getBestCmap() or {}
        for char in characters:
            name=cmap.get(ord(char))
            if name is None:skipped.append(dict(character=char,reason='missing cmap'));continue
            bounds=BoundsPen(glyphs);glyphs[name].draw(bounds)
            if bounds.bounds is None:skipped.append(dict(character=char,reason='empty glyph'));continue
            x0,y0,x1,y1=bounds.bounds
            extent=max(x1-x0,y1-y0)
            if extent<=0:skipped.append(dict(character=char,reason='degenerate glyph'));continue
            scale=(511-2*padding)/extent
            # Convert font y-up to SVG y-down; align PNG and vector exactly.
            transform=(scale,0,0,-scale,(511-(x1-x0)*scale)/2-x0*scale,(511-(y1-y0)*scale)/2+y1*scale)
            svgpen=SVGPathPen(glyphs,ntos=lambda value:format(value,'.6f').rstrip('0').rstrip('.'))
            cubic=Qu2CuPen(svgpen,max_err=.05,all_cubic=True)
            glyphs[name].draw(TransformPen(cubic,transform))
            path=svgpen.getCommands()
            # SVGPathPen writes z and may omit repeated commands; expand explicitly.
            from fontTools.svgLib.path import parse_path
            from fontTools.pens.recordingPen import RecordingPen
            pen=RecordingPen();parse_path(path,pen)
            pieces=[]
            for operator,args in pen.value:
                if operator=='closePath':pieces.append('Z')
                elif operator in {'moveTo','lineTo','curveTo'}:
                    cmd={'moveTo':'M','lineTo':'L','curveTo':'C'}[operator]
                    pieces.append(cmd+' '+' '.join(format(v,'.6f').rstrip('0').rstrip('.') for point in args for v in point))
                else:raise ValueError(f'Unsupported pen operation {operator}')
            path=' '.join(pieces)
            svg=svg_document(path)
            (output/'svg'/f'{char}.svg').write_text(svg)
            cairosvg.svg2png(bytestring=svg.encode(),write_to=str(output/'images'/f'{char}.png'),background_color='white')
            records.append(dict(font_name=Path(font_path).stem,glyph_name=char,glyph_path=path))
    with (output/'glyphs.jsonl').open('w') as handle:
        for record in records:handle.write(json.dumps(record,ensure_ascii=False)+'\n')
    report=dict(exported=len(records),skipped=skipped,canvas=512,coordinate_max=511,padding=padding,
                alignment='Per-glyph tight bounding box, aspect preserved. PNG and SVG share the same transform.')
    (output/'export.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if not records:raise ValueError('No nonempty requested characters in font; see export.json')
    return report
