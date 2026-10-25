"""Variant 3 of the app icon: recreation of the reference image the user
pasted in chat — a blue "AI brain" (circuit-pattern lobes) wired to four
colored gears (orange/green/purple/red) inside a dotted navy circle, on a
white background. There is no file on disk for that pasted image (chat
attachments aren't exposed to the filesystem in this environment), so this
redraws the same composition with Pillow primitives rather than editing the
original bytes.

Outputs:
    assets/cervix_via_ai_variant3.png   (512 px)
    assets/cervix_via_ai_variant3.ico

Run:  python scripts/make_icon_variant3.py
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "assets"
OUT.mkdir(exist_ok=True)

S = 1024
WHITE = (255, 255, 255)
NAVY = (16, 34, 64)
BLUE_LIGHT = (86, 170, 235)
BLUE_DARK = (25, 100, 190)
ORANGE = (247, 165, 50)
GREEN = (117, 190, 80)
PURPLE = (150, 120, 210)
RED = (230, 90, 80)


def _dotted_circle(d: ImageDraw.ImageDraw, cx: int, cy: int, r: int, n: int = 40, dot_r: int = 6) -> None:
    for i in range(n):
        a = 2 * math.pi * i / n
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        d.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=NAVY)


def _gear(d: ImageDraw.ImageDraw, cx: int, cy: int, r_outer: int, r_inner: int,
          hole_r: int, teeth: int, color: tuple[int, int, int], outline_w: int) -> None:
    pts = []
    n = teeth * 2
    tooth_half_angle = (2 * math.pi / teeth) * 0.28
    for i in range(n):
        a = 2 * math.pi * i / n
        if i % 2 == 0:
            for da in (-tooth_half_angle, tooth_half_angle):
                pts.append((cx + r_outer * math.cos(a + da), cy + r_outer * math.sin(a + da)))
        else:
            pts.append((cx + r_inner * math.cos(a), cy + r_inner * math.sin(a)))
    d.polygon(pts, fill=color, outline=NAVY, width=outline_w)
    d.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], outline=NAVY, width=outline_w)
    d.ellipse([cx - hole_r, cy - hole_r, cx + hole_r, cy + hole_r], fill=WHITE, outline=NAVY, width=outline_w)


def _wire(d: ImageDraw.ImageDraw, start: tuple[int, int], corner: tuple[int, int],
          end: tuple[int, int], color: tuple[int, int, int], width: int, node_r: int) -> None:
    d.line([start, corner], fill=color, width=width)
    d.line([corner, end], fill=color, width=width)
    d.ellipse([start[0] - node_r, start[1] - node_r, start[0] + node_r, start[1] + node_r],
              fill=WHITE, outline=color, width=max(3, width // 2))
    d.ellipse([end[0] - node_r, end[1] - node_r, end[0] + node_r, end[1] + node_r],
              fill=color, outline=WHITE, width=max(3, width // 2))


def _hemisphere_mask(size: int, cx: int, cy: int, w: int, h: int, flip: int) -> Image.Image:
    """A rounded lobe with 4 outward knuckle-bumps on its outer edge — the
    classic flat-icon way to fake a brain-fold silhouette out of primitives."""
    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                          radius=min(w, h) * 0.42, fill=255)
    outer_x = cx + flip * w / 2
    bump_r = h * 0.17
    for t in (-0.62, -0.2, 0.22, 0.6):
        by = cy + t * h / 2
        md.ellipse([outer_x - bump_r, by - bump_r, outer_x + bump_r, by + bump_r], fill=255)
    return mask


def _brain(img: Image.Image, cx: int, cy: int, w: int, h: int) -> None:
    size = img.size[0]
    lobe_w = w / 2 + h * 0.1
    left_mask = _hemisphere_mask(size, cx - w / 4 + h * 0.02, cy, lobe_w, h, flip=-1)
    right_mask = _hemisphere_mask(size, cx + w / 4 - h * 0.02, cy, lobe_w, h, flip=1)
    combined = ImageChops.lighter(left_mask, right_mask)

    dilated = combined.filter(ImageFilter.MaxFilter(37))
    ring = ImageChops.subtract(dilated, combined)

    navy_layer = Image.new("RGB", img.size, NAVY)
    img.paste(navy_layer, (0, 0), ring)
    light_layer = Image.new("RGB", img.size, BLUE_LIGHT)
    img.paste(light_layer, (0, 0), left_mask)
    dark_layer = Image.new("RGB", img.size, BLUE_DARK)
    img.paste(dark_layer, (0, 0), right_mask)

    d = ImageDraw.Draw(img)
    d.line([(cx, cy - h / 2 + 10), (cx, cy + h / 2 - 10)], fill=NAVY, width=9)

    nodes_left = [(-0.30, -0.18), (-0.44, 0.06), (-0.20, 0.30), (-0.36, 0.38)]
    nodes_right = [(0.30, -0.18), (0.44, 0.06), (0.20, 0.30), (0.36, 0.38)]
    hub = (cx, cy)
    for nx, ny in nodes_left + nodes_right:
        px, py = cx + nx * w, cy + ny * h
        d.line([hub, (px, py)], fill=WHITE, width=6)
        d.ellipse([px - 15, py - 15, px + 15, py + 15], fill=WHITE, outline=NAVY, width=5)
    d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=WHITE, outline=NAVY, width=5)


def build() -> None:
    img = Image.new("RGB", (S, S), WHITE)
    d = ImageDraw.Draw(img)

    cx, cy = S // 2, S // 2
    _dotted_circle(d, cx, cy, r=440, n=56, dot_r=9)

    gear_r = 150
    gear_positions = {
        "orange": (238, 238, ORANGE),
        "green": (786, 238, GREEN),
        "purple": (238, 786, PURPLE),
        "red": (786, 786, RED),
    }
    for gx, gy, color in gear_positions.values():
        _gear(d, gx, gy, r_outer=gear_r, r_inner=gear_r * 0.82, hole_r=gear_r * 0.42,
              teeth=8, color=color, outline_w=10)

    _brain(img, cx, cy, w=520, h=440)
    d = ImageDraw.Draw(img)

    brain_edge = 300
    _wire(d, (238, 238), (cx - brain_edge, cy - 120), (cx - 90, cy - 90), ORANGE, 12, 16)
    _wire(d, (786, 238), (cx + brain_edge, cy - 120), (cx + 90, cy - 90), GREEN, 12, 16)
    _wire(d, (238, 786), (cx - brain_edge, cy + 120), (cx - 90, cy + 90), PURPLE, 12, 16)
    _wire(d, (786, 786), (cx + brain_edge, cy + 120), (cx + 90, cy + 90), RED, 12, 16)

    img = img.resize((512, 512), Image.LANCZOS)

    png = OUT / "cervix_via_ai_variant3.png"
    img.save(png)
    ico = OUT / "cervix_via_ai_variant3.ico"
    img.convert("RGBA").save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                          (128, 128), (256, 256)])
    print(f"wrote {png.name} and {ico.name} in {OUT}")


if __name__ == "__main__":
    build()
