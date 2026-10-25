"""Install the user-supplied "DEEP LEARNING + INTEROPERABILITY" artwork
(Desktop\\DEEP LEARNING + INTEROPERABILITY.png) as the project's actual app
icon, replacing the previous Pillow-generated designs. Used as-is (no
recolor, no wine-background composite) per the user's instruction to use
that exact image.

Outputs (overwrites in place — the desktop shortcut already points here):
    assets/cervix_via_ai.png   (square, 512 px)
    assets/cervix_via_ai.ico   (16/24/32/48/64/128/256)

Run:  python scripts/install_user_icon.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

SRC = Path.home() / "Desktop" / "DEEP LEARNING + INTEROPERABILITY.png"
OUT = Path(__file__).resolve().parents[1] / "assets"
OUT.mkdir(exist_ok=True)


def build() -> None:
    img = Image.open(SRC).convert("RGB")
    side = max(img.size)
    square = ImageOps.pad(img, (side, side), color=(255, 255, 255), centering=(0.5, 0.5))
    square = square.resize((512, 512), Image.LANCZOS)

    png = OUT / "cervix_via_ai.png"
    square.save(png)
    ico = OUT / "cervix_via_ai.ico"
    square.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                            (128, 128), (256, 256)])
    print(f"wrote {png.name} and {ico.name} in {OUT} from {SRC}")


if __name__ == "__main__":
    build()
