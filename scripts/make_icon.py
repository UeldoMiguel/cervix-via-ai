"""Generate the app icon: a neural network feeding a chain-link (data
exchange) symbol — Deep Learning + Interoperability, the two architectural
pillars this project actually adds structure around (the AI classifies, FHIR
lets that result travel). Same pattern as the sibling cachoeirinha-regulation
project's scripts/make_icon.py (pure Pillow, deterministic), palette matches
this project's own brand (frontend/config.py: ACCENT/ACCENT_SOFT, and the
wine background used across the slide deck/dashboard header).

Outputs:
    assets/cervix_via_ai.png   (512 px)
    assets/cervix_via_ai.ico   (16/24/32/48/64/128/256)

Run:  python scripts/make_icon.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "assets"
OUT.mkdir(exist_ok=True)

S = 512
WINE = (42, 10, 23)          # dark background, matches frontend header gradient end
DARK = (18, 5, 10)
MAGENTA = (173, 20, 87)      # ACCENT
TEAL = (0, 131, 143)         # IoT tag colour, reused here for the input layer
WHITE = (255, 255, 255)


def _bg(img: Image.Image) -> None:
    """Vertical wine -> near-black gradient on a rounded square, same
    construction as the sibling icon's gradient background."""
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


def _network(d: ImageDraw.ImageDraw) -> tuple[int, int]:
    """3 -> 3 -> 1 layered network: input/hidden layers in a teal->magenta
    gradient (Deep Learning), converging on a single output node that feeds
    the link symbol."""
    layers_x = [96, 186, 276]
    input_y = [176, 256, 336]
    hidden_y = [196, 256, 316]
    output_y = [256]
    layers_y = [input_y, hidden_y, output_y]
    node_r = [20, 18, 24]

    positions = []
    for xi, (x, ys) in enumerate(zip(layers_x, layers_y)):
        col = []
        for y in ys:
            col.append((x, y))
        positions.append(col)

    # edges, coloured along the teal -> magenta gradient by source layer
    for li in range(len(positions) - 1):
        t = li / max(1, len(positions) - 2)
        color = _lerp(TEAL, MAGENTA, t)
        for (x0, y0) in positions[li]:
            for (x1, y1) in positions[li + 1]:
                d.line([(x0, y0), (x1, y1)], fill=color, width=5)

    # nodes on top of the edges
    for li, col in enumerate(positions):
        t = li / max(1, len(positions) - 1)
        color = _lerp(TEAL, MAGENTA, t)
        for (x, y) in col:
            r = node_r[li]
            d.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=WHITE, width=5)

    out_x, out_y = positions[-1][0]
    return out_x, out_y


def _chain_link(d: ImageDraw.ImageDraw, cx: int, cy: int, bg: tuple[int, int, int]) -> None:
    """Two interlocked rounded-rectangle rings — the classic interoperability
    / data-exchange glyph — picking up directly from the network's output.
    The back ring is "broken" where the front ring crosses it, so the two
    read as woven together rather than two flat overlapping outlines."""
    w, h = 100, 60
    ring_width = 20
    offset = 34

    back = [cx - offset - w / 2, cy - h / 2, cx - offset + w / 2, cy + h / 2]
    front = [cx + offset - w / 2, cy - h / 2 + 10, cx + offset + w / 2, cy + h / 2 + 10]

    d.rounded_rectangle(back, radius=h / 2, outline=WHITE, width=ring_width)
    # erase the strip of the back ring hidden behind the front ring
    gap = [front[0] + ring_width * 0.4, front[1] - 4, front[0] + w * 0.62, front[3] + 4]
    d.rectangle(gap, fill=bg)
    d.rounded_rectangle(front, radius=h / 2, outline=WHITE, width=ring_width)


def build() -> None:
    img = Image.new("RGB", (S, S), WINE)
    _bg(img)
    d = ImageDraw.Draw(img)

    out_x, out_y = _network(d)
    link_cx = out_x + 124
    d.line([(out_x + 22, out_y), (link_cx - 84, out_y + 4)], fill=MAGENTA, width=5)
    bg_here = _lerp(WINE, DARK, (out_y + 4) / (S - 1))
    _chain_link(d, link_cx, out_y + 4, bg=bg_here)

    rgba = img.convert("RGBA")
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=96, fill=255)
    rgba.putalpha(mask)

    png = OUT / "cervix_via_ai.png"
    rgba.save(png)
    ico = OUT / "cervix_via_ai.ico"
    rgba.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                          (128, 128), (256, 256)])
    print(f"wrote {png.name} and {ico.name} in {OUT}")


if __name__ == "__main__":
    build()
