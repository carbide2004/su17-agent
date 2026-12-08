"""Procedural high-DPI industrial textures (zone signs, shipping/hazmat labels, liquid spill puddles).

Pure PIL + numpy (no external downloads). Output PNGs are bound via UsdUVTexture in sitl_scene.py
so warehouse bay codes, shipping labels, and realistic anomalies render crisply in Isaac Sim 5.0.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont


_FONT_CANDIDATES_BOLD = (
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
    '/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    'C:/Windows/Fonts/msyhbd.ttc',
    'C:/Windows/Fonts/arialbd.ttf',
)
_FONT_CANDIDATES_REG = (
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    'C:/Windows/Fonts/msyh.ttc',
    'C:/Windows/Fonts/arial.ttf',
)


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (_FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REG):
        if Path(path).is_file():
            try:
                # Index 2 selects Simplified Chinese (SC) in NotoSansCJK.ttc; fall back to 0 for TTF/msyh.
                idx = 2 if path.endswith('NotoSansCJK-Bold.ttc') or path.endswith('NotoSansCJK-Regular.ttc') else 0
                return ImageFont.truetype(path, size, index=idx)
            except OSError:
                try:
                    return ImageFont.truetype(path, size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _add_subtle_grain(im: Image.Image, seed: int, strength: int = 8) -> Image.Image:
    """Add subtle photographic print/metal surface variation so signs never look like flat digital vectors."""
    rng = random.Random(seed)
    w, h = im.size
    noise = Image.new('L', (w // 4, h // 4))
    noise.putdata([128 + rng.randint(-strength, strength) for _ in range((w // 4) * (h // 4))])
    noise = noise.resize((w, h), Image.Resampling.BILINEAR)
    # Blend very lightly
    rgb = im.convert('RGB')
    r, g, b = rgb.split()
    from PIL import ImageChops
    n_pos = ImageChops.subtract(noise, Image.new('L', (w, h), 128))
    n_neg = ImageChops.subtract(Image.new('L', (w, h), 128), noise)
    r = ImageChops.subtract(ImageChops.add(r, n_pos), n_neg)
    g = ImageChops.subtract(ImageChops.add(g, n_pos), n_neg)
    b = ImageChops.subtract(ImageChops.add(b, n_pos), n_neg)
    return Image.merge('RGB', (r, g, b))


def _draw_centered(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font, fill):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), text, font=font, fill=fill)


def _draw_barcode(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, seed_text: str, fill=(24, 24, 24)):
    rng = random.Random(hashlib.sha256(seed_text.encode('utf-8')).hexdigest())
    x = x0
    while x < x1 - 4:
        bar_w = rng.choice((3, 5, 8, 12))
        gap_w = rng.choice((3, 5, 7))
        if x + bar_w > x1:
            break
        draw.rectangle((x, y0, x + bar_w, y1), fill=fill)
        x += bar_w + gap_w


def render_zone_sign(
    out_path: Path,
    *,
    code: str,
    subtitle: str = '',
    theme: str = 'yellow_black',
    size: tuple[int, int] | None = None,
    strip: bool = False,
) -> Path:
    """Render a crisp industrial rack-beam strip plate or wall-mounted safety metal sign."""
    if size is None:
        size = (1024, 240) if strip else (768, 384)
    w, h = size
    themes = {
        'yellow_black': ((232, 186, 36), (26, 28, 30), (26, 28, 30), (242, 204, 62)),
        'blue_white': ((26, 78, 146), (242, 245, 248), (242, 245, 248), (18, 58, 112)),
        'red_white': ((186, 36, 34), (246, 246, 244), (246, 246, 244), (146, 24, 24)),
        'hazard_yellow': ((235, 190, 32), (22, 22, 22), (22, 22, 22), (22, 22, 22)),
    }
    bg, fg, border, accent = themes.get(theme, themes['yellow_black'])
    im = Image.new('RGB', (w, h), bg)
    d = ImageDraw.Draw(im)

    # Outer metal rim and inner border
    d.rectangle((0, 0, w - 1, h - 1), outline=(70, 74, 78), width=6)
    d.rectangle((14, 14, w - 15, h - 15), outline=border, width=8)

    if strip and subtitle:
        # Sleek horizontal rack-beam strip: [ CODE | SUBTITLE ]
        split_x = int(w * 0.37)
        d.rectangle((20, 20, split_x, h - 21), fill=accent)
        d.line((split_x, 18, split_x, h - 19), fill=border, width=7)
        _draw_centered(d, (20 + split_x) / 2, h * 0.50, code, _load_font(int(h * 0.54), bold=True), fg)
        _draw_centered(d, (split_x + w - 20) / 2, h * 0.50, subtitle, _load_font(int(h * 0.38), bold=True), fg)
    elif theme == 'hazard_yellow':
        stripe_h = int(h * 0.20)
        d.rectangle((20, 20, w - 21, 20 + stripe_h), fill=(24, 24, 24))
        for sx in range(-h, w + h, 56):
            poly = [(sx, 20 + stripe_h), (sx + 28, 20 + stripe_h), (sx + 56, 20), (sx + 28, 20)]
            d.polygon(poly, fill=(235, 190, 32))
        d.rectangle((14, 14, w - 15, h - 15), outline=border, width=8)
        _draw_centered(d, w / 2, int(h * 0.55), code, _load_font(int(h * 0.24), bold=True), fg)
        if subtitle:
            _draw_centered(d, w / 2, int(h * 0.80), subtitle, _load_font(int(h * 0.13), bold=True), fg)
    elif subtitle:
        d.rectangle((20, int(h * 0.67), w - 21, h - 21), fill=accent)
        code_font = _load_font(int(h * 0.44) if len(code) <= 5 else int(h * 0.28), bold=True)
        _draw_centered(d, w / 2, int(h * 0.36), code, code_font, fg)
        sub_fill = fg if theme != 'blue_white' else (242, 245, 248)
        _draw_centered(d, w / 2, int(h * 0.80), subtitle, _load_font(int(h * 0.15), bold=True), sub_fill)
    else:
        code_font = _load_font(int(h * 0.52) if len(code) <= 5 else int(h * 0.30), bold=True)
        _draw_centered(d, w / 2, int(h * 0.50), code, code_font, fg)

    # Corner mounting rivets for realism
    pad = 28 if strip else 36
    rad = 6 if strip else 8
    for rx, ry in ((pad, pad), (w - pad, pad), (pad, h - pad), (w - pad, h - pad)):
        d.ellipse((rx - rad, ry - rad, rx + rad, ry + rad), fill=(120, 124, 128), outline=(45, 48, 52), width=2)

    im = _add_subtle_grain(im, hash(code + subtitle) & 0xFFFF, strength=7)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format='PNG')
    return out_path


def render_shipping_label(
    out_path: Path,
    *,
    code: str,
    title: str,
    warning: str = '',
    style: str = 'thermal',
    size: tuple[int, int] = (768, 512),
) -> Path:
    """Render a realistic thermal shipping label or hazmat drum sticker."""
    w, h = size
    if style == 'hazmat':
        im = Image.new('RGB', (w, h), (242, 240, 234))
        d = ImageDraw.Draw(im)
        d.rectangle((14, 14, w - 15, h - 15), outline=(30, 30, 30), width=8)
        # Red warning header bar
        d.rectangle((22, 22, w - 23, 130), fill=(196, 34, 30))
        _draw_centered(d, w / 2, 76, warning or 'DANGER · FLAMMABLE', _load_font(54, True), (250, 250, 248))
        # Left red hazmat diamond
        cx, cy, r = 155, 315, 110
        d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=(208, 42, 36), outline=(24, 24, 24))
        d.polygon([(cx, cy - r + 14), (cx + r - 14, cy), (cx, cy + r - 14), (cx - r + 14, cy)], outline=(248, 248, 246), width=5)
        _draw_centered(d, cx, cy - 10, '3', _load_font(74, True), (250, 250, 248))
        _draw_centered(d, cx, cy + 48, '危化品', _load_font(28, True), (250, 250, 248))
        # Right text block
        _draw_centered(d, 510, 230, code, _load_font(78, True), (24, 24, 24))
        _draw_centered(d, 510, 325, title, _load_font(46, True), (180, 30, 28))
        _draw_barcode(d, 320, 385, w - 45, h - 42, code + title)
    else:
        # Matte off-white thermal shipping / warehouse SKU label
        im = Image.new('RGB', (w, h), (238, 234, 224))
        d = ImageDraw.Draw(im)
        d.rectangle((14, 14, w - 15, h - 15), outline=(28, 28, 28), width=7)
        # Header band
        d.rectangle((22, 22, w - 23, 128), fill=(28, 30, 32))
        _draw_centered(d, w / 2, 75, code, _load_font(74, True), (244, 242, 236))
        # Middle title + optional red warning badge
        if warning:
            d.rectangle((36, 152, w - 36, 250), fill=(198, 40, 36))
            _draw_centered(d, w / 2, 201, warning, _load_font(54, True), (250, 248, 244))
            _draw_centered(d, w / 2, 308, title, _load_font(46, True), (28, 28, 28))
        else:
            _draw_centered(d, w / 2, 235, title, _load_font(58, True), (28, 28, 28))
        d.line((30, 362, w - 30, 362), fill=(35, 35, 35), width=4)
        _draw_barcode(d, 48, 382, w - 48, h - 38, code + title + warning)

    im = _add_subtle_grain(im, hash(code + title + style) & 0xFFFF, strength=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format='PNG')
    return out_path


def render_spill_puddle(
    out_path: Path,
    *,
    color_rgb: tuple[int, int, int] = (34, 58, 74),
    seed: int = 42,
    size: int = 512,
) -> Path:
    """Render an organic, irregular glossy liquid spill texture with soft feathered alpha edge."""
    rng = random.Random(seed)
    mask = Image.new('L', (size, size), 0)
    md = ImageDraw.Draw(mask)
    cx = cy = size * 0.5

    # Main irregular multi-lobe spill body
    pts = []
    n_angles = 48
    phase1, phase2, phase3 = rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    for i in range(n_angles):
        ang = 2.0 * math.pi * i / n_angles
        rad = size * (
            0.31
            + 0.075 * math.sin(2 * ang + phase1)
            + 0.055 * math.cos(3 * ang + phase2)
            + 0.032 * math.sin(5 * ang + phase3)
        )
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    md.polygon(pts, fill=235)

    # Secondary flow lobe & realistic satellite droplets
    for _ in range(3):
        lx = cx + rng.uniform(-0.18, 0.22) * size
        ly = cy + rng.uniform(-0.18, 0.18) * size
        rx = rng.uniform(0.08, 0.16) * size
        ry = rng.uniform(0.06, 0.13) * size
        md.ellipse((lx - rx, ly - ry, lx + rx, ly + ry), fill=225)
    for _ in range(12):
        ang = rng.uniform(0, 6.28)
        dist = rng.uniform(0.32, 0.46) * size
        dx = cx + dist * math.cos(ang)
        dy = cy + dist * math.sin(ang)
        dr = rng.uniform(0.012, 0.032) * size
        md.ellipse((dx - dr, dy - dr, dx + dr, dy + dr), fill=215)

    mask = mask.filter(ImageFilter.GaussianBlur(radius=5.5))

    # Color layer: darker viscous center + slight specular tint rim
    rgb = Image.new('RGB', (size, size), color_rgb)
    rd = ImageDraw.Draw(rgb)
    darker = tuple(max(8, int(c * 0.62)) for c in color_rgb)
    lighter = tuple(min(255, int(c * 1.25 + 18)) for c in color_rgb)
    rd.ellipse((cx - size * 0.24, cy - size * 0.20, cx + size * 0.24, cy + size * 0.20), fill=darker)
    rd.ellipse((cx - size * 0.14, cy - size * 0.11, cx + size * 0.04, cy + size * 0.02), fill=lighter)
    rgb = rgb.filter(ImageFilter.GaussianBlur(radius=18))

    rgba = rgb.convert('RGBA')
    rgba.putalpha(mask)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(out_path, format='PNG')
    return out_path
