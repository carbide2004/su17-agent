from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'integrations') not in sys.path:
    sys.path.insert(0, str(ROOT / 'integrations'))

from sitl_textures import render_shipping_label, render_spill_puddle, render_zone_sign


class TextureGenerationTests(unittest.TestCase):
    def test_generates_zone_sign_labels_and_alpha_puddle(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = render_zone_sign(d / 'z.png', code='W-02', subtitle='西区 2 跨', theme='yellow_black')
            p2 = render_zone_sign(d / 'h.png', code='高压危险 400V', subtitle='配电柜#03', theme='hazard_yellow')
            p3 = render_shipping_label(d / 'sku.png', code='SKU-4082', title='易碎品', warning='FRAGILE', style='thermal')
            p4 = render_shipping_label(d / 'haz.png', code='CHEM-07', title='异丙醇溶剂', warning='易燃液体', style='hazmat')
            p5 = render_spill_puddle(d / 'spill.png', color_rgb=(158, 108, 24), seed=2026)
            for p in (p1, p2, p3, p4):
                with Image.open(p) as im:
                    self.assertEqual(im.mode, 'RGB')
                    self.assertGreater(im.width, 200)
            with Image.open(p5) as im:
                self.assertEqual(im.mode, 'RGBA')
                alpha = im.getchannel('A')
                lo, hi = alpha.getextrema()
                self.assertEqual(lo, 0)
                self.assertGreater(hi, 180)
