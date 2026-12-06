import json
from pathlib import Path
import tempfile
import unittest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from font_components.fonts import export_font
from font_components.normalization import normalize_path,parse,verify_order
from font_components.path_order import normalize_svg_with_order

class PipelineTests(unittest.TestCase):
    def test_ttf_svg_png_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);builder=FontBuilder(1000,isTTF=True)
            builder.setupGlyphOrder(['.notdef','test'])
            blank=TTGlyphPen(None)
            pen=TTGlyphPen(None);pen.moveTo((100,100));pen.qCurveTo((500,900),(900,100));pen.lineTo((100,100));pen.closePath()
            builder.setupGlyf({'.notdef':blank.glyph(),'test':pen.glyph()})
            builder.setupHorizontalMetrics({'.notdef':(1000,0),'test':(1000,100)})
            builder.setupHorizontalHeader(ascent=900,descent=-100)
            builder.setupCharacterMap({ord('字'):'test'})
            builder.setupNameTable({'familyName':'SyntheticTest','styleName':'Regular'})
            builder.setupOS2();builder.setupPost();builder.setupMaxp();builder.save(root/'synthetic.ttf')
            report=export_font(root/'synthetic.ttf',['字','缺'],root/'output')
            self.assertEqual(report['exported'],1);self.assertEqual(len(report['skipped']),1)
            record=json.loads((root/'output/glyphs.jsonl').read_text())
            contours=parse(record['glyph_path']);self.assertTrue(any(cmd=='C' for c in contours for cmd,_ in c))
            self.assertTrue((root/'output/images/字.png').is_file())
            for contour in contours:
                self.assertTrue(all(0<=v<=511 for _,values in contour for v in values))
    def test_closed_path_geometry_and_order(self):
        paths=['M 5 0 L 9 4 L 0 3 Z','M 5 0 C 9 0 9 4 0 3 L 5 0 Z','M 0 0 L 1 1 M 3 3 L 4 4']
        for path in paths:
            result,_=normalize_path(path,normalize_svg_with_order,quantize=True)
            verify_order(parse(result))
            self.assertEqual(normalize_path(result,normalize_svg_with_order,quantize=True)[0],result)

if __name__=='__main__':unittest.main()
