"""Variant 2 of the app icon: same concept (Deep Learning + Interoperability)
as make_icon.py, different composition — a radial/synapse-style node cluster
(Deep Learning) orbiting a central hub that flows into an infinity loop
(continuous data exchange / interoperability), instead of the linear
feedforward-network + chain-link layout of the original.

Outputs:
    assets/cervix_via_ai_variant2.png   (512 px)
    assets/cervix_via_ai_variant2.ico

Run:  python scripts/make_icon_variant2.py
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "assets"
OUT.mkdir(exist_ok=True)

S = 512
WINE = (42, 10, 23)
DARK = (18, 5, 10)
MAGENTA = (173, 20, 87)
TEAL = (0, 131, 143)
LAVENDER = (99, 91, 148)
WHITE = (255, 255, 255)


def _bg(img: Image.Image) -> None:
    grad = Image.new("RGB", (1, S))
    for y in range(S):
        t = y / (S - 1)
        grad.putpixel((0, y), tuple(round(WINE[i] + (DARK[i] - WINE[i]) * t) for i in range(3)))
    grad = grad.resize((S, S))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=96, fill=255)
    img.paste(grad, (0, 0), mask)


def _lerp(c1, c2, t):
    return tuple(round(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def _synapse_cluster(d: ImageDraw.ImageDraw, cx: int, cy: int, radius: int) -> tuple[int, int]:
    """A ring of outer nodes orbiting a bright hub, all cross-connected —
    reads as a neural cluster / synapse rather than a layered diagram."""
    n = 6
    outer = []
    for i in range(n):
        angle = math.pi * 2 * i / n - math.pi / 2
        x = cx + radius * math.cos(angle)
        y = cy + radius * math.sin(angle)
        outer.append((x, y))

    # cross-links between outer nodes (teal -> lavender gradient by index)
    for i in range(n):
        for j in range(i + 1, n):
            t = ((i + j) / (2 * (n - 1)))
            color = _lerp(TEAL, LAVENDER, t)
            d.line([outer[i], outer[j]], fill=color, width=3)

    # spokes from hub to each outer node
    for i, (x, y) in enumerate(outer):
        t = i / (n - 1)
        color = _lerp(TEAL, MAGENTA, t)
        d.line([(cx, cy), (x, y)], fill=color, width=5)

    # outer nodes
    for i, (x, y) in enumerate(outer):
        t = i / (n - 1)
        color = _lerp(TEAL, LAVENDER, t)
        r = 16
        d.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=WHITE, width=4)

    # hub node
    r = 26
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=MAGENTA, outline=WHITE, width=5)
    return cx, cy


def _infinity(d: ImageDraw.ImageDraw, cx: int, cy: int, lobe_w: int, lobe_h: int, width: int) -> None:
    """Two overlapping rounded-rectangle loops forming an infinity symbol —
    continuous, closed-loop data exchange (interoperability)."""
    offset = lobe_w * 0.42
    left = [cx - offset - lobe_w / 2, cy - lobe_h / 2, cx - offset + lobe_w / 2, cy + lobe_h / 2]
    right = [cx + offset - lobe_w / 2, cy - lobe_h / 2, cx + offset + lobe_w / 2, cy + lobe_h / 2]
    d.rounded_rectangle(left, radius=lobe_h / 2, outline=WHITE, width=width)
    d.rounded_rectangle(right, radius=lobe_h / 2, outline=WHITE, width=width)


def build() -> None:
    img = Image.new("RGB", (S, S), WINE)
    _bg(img)
    d = ImageDraw.Draw(img)

    hub_x, hub_y = _synapse_cluster(d, cx=196, cy=196, radius=92)

    link_cx, link_cy = 320, 340
    d.line([(hub_x + 40, hub_y + 40), (link_cx - 70, link_cy - 30)], fill=MAGENTA, width=5)
    _infinity(d, link_cx, link_cy, lobe_w=110, lobe_h=64, width=20)

    rgba = img.convert("RGBA")
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=96, fill=255)
    rgba.putalpha(mask)

    png = OUT / "cervix_via_ai_variant2.png"
    rgba.save(png)
    ico = OUT / "cervix_via_ai_variant2.ico"
    rgba.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                          (128, 128), (256, 256)])
    print(f"wrote {png.name} and {ico.name} in {OUT}")


if __name__ == "__main__":
    build()
