"""Exibicao de imagens no terminal com blocos Unicode e cores ANSI 24-bit.

Tecnica: caractere U+2584 (meio bloco inferior); cada caractere representa dois
pixels na vertical — fundo = pixel de cima, frente = pixel de baixo. Requer
terminal com TrueColor (Windows Terminal, VS Code); nao funciona no CMD.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

_ANSI_RESET = "\033[0m"

def show_image_terminal(
    image: str | Path | np.ndarray | "Image.Image",
    width: int = 80,
    title: str = "",
) -> None:    
    # --- carregamento ---
    if isinstance(image, (str, Path)):
        img = Image.open(image).convert("RGB")
    elif isinstance(image, np.ndarray):
        arr = np.clip(image, 0, 255).astype(np.uint8)
        if arr.ndim == 2:                          # grayscale → RGB
            arr = np.stack([arr] * 3, axis=-1)
        img = Image.fromarray(arr)
    else:
        img = image.convert("RGB")

    # --- redimensionamento proporcional ---
    orig_w, orig_h = img.size
    new_w = min(width, orig_w)
    new_h = max(2, int(orig_h * new_w / orig_w))
    if new_h % 2:
        new_h += 1
    img = img.resize((new_w, new_h), Image.LANCZOS)
    px = np.array(img)                             # (H, W, 3) uint8

    # --- impressão ---
    sep = "  " + "─" * new_w
    if title:
        print(f"\n  \033[1m{title}\033[0m")
        print(sep)

    output_lines: list[str] = []
    for row in range(0, new_h - 1, 2):
        line_chars: list[str] = ["  "]
        for col in range(new_w):
            r1, g1, b1 = int(px[row,     col, 0]), int(px[row,     col, 1]), int(px[row,     col, 2])
            r2, g2, b2 = int(px[row + 1, col, 0]), int(px[row + 1, col, 1]), int(px[row + 1, col, 2])
            line_chars.append(
                f"\033[48;2;{r1};{g1};{b1}m"   # bg = pixel superior
                f"\033[38;2;{r2};{g2};{b2}m"   # fg = pixel inferior
                "▄"
            )
        line_chars.append(_ANSI_RESET)
        output_lines.append("".join(line_chars))

    print("\n".join(output_lines))
    if title:
        print(sep + "\n")

def show_images_terminal(
    images: list,
    titles: list[str] | None = None,
    width_per_image: int = 38,
) -> None:

    if not images:
        return
    titles = titles or [""] * len(images)

    # normaliza todas para PIL RGB e mesmo tamanho
    pil_images: list[Image.Image] = []
    for img in images:
        if isinstance(img, (str, Path)):
            pil_images.append(Image.open(img).convert("RGB"))
        elif isinstance(img, np.ndarray):
            arr = np.clip(img, 0, 255).astype(np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            pil_images.append(Image.fromarray(arr))
        else:
            pil_images.append(img.convert("RGB"))

    # redimensiona cada imagem para width_per_image
    scaled: list[np.ndarray] = []
    for img in pil_images:
        orig_w, orig_h = img.size
        new_h = max(2, int(orig_h * width_per_image / orig_w))
        if new_h % 2:
            new_h += 1
        scaled.append(np.array(img.resize((width_per_image, new_h), Image.LANCZOS)))

    max_rows = max(px.shape[0] for px in scaled)

    # imprime títulos
    header = "  "
    for t in titles:
        header += t[:width_per_image].ljust(width_per_image) + "  "
    print(f"\n\033[1m{header}\033[0m")

    # imprime linhas de pixel lado a lado
    for row in range(0, max_rows - 1, 2):
        line = "  "
        for px in scaled:
            h = px.shape[0]
            for col in range(width_per_image):
                r1 = int(px[row,     col, 0]) if row     < h else 0
                g1 = int(px[row,     col, 1]) if row     < h else 0
                b1 = int(px[row,     col, 2]) if row     < h else 0
                r2 = int(px[row + 1, col, 0]) if row + 1 < h else 0
                g2 = int(px[row + 1, col, 1]) if row + 1 < h else 0
                b2 = int(px[row + 1, col, 2]) if row + 1 < h else 0
                line += (
                    f"\033[48;2;{r1};{g1};{b1}m"
                    f"\033[38;2;{r2};{g2};{b2}m▄"
                )
            line += _ANSI_RESET + "  "
        print(line)
    print()


def show_gradcam_terminal(
    original: str | Path | np.ndarray | "Image.Image",
    heatmap: np.ndarray,
    prob: float,
    threshold: float = 0.5,
    width: int = 60,
) -> None:
   
    # --- prepara imagem original ---
    if isinstance(original, (str, Path)):
        orig_pil = Image.open(original).convert("RGB")
    elif isinstance(original, np.ndarray):
        orig_pil = Image.fromarray(np.clip(original, 0, 255).astype(np.uint8))
    else:
        orig_pil = original.convert("RGB")

    w_each = width // 2

    # --- cria overlay GradCAM ---
    orig_arr = np.array(orig_pil.convert("RGB")).astype(np.uint8)
    hm_resized = cv2.resize(heatmap, (orig_arr.shape[1], orig_arr.shape[0]))
    hm_u8 = (np.clip(hm_resized, 0, 1) * 255).astype(np.uint8)
    hm_color = cv2.cvtColor(cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_arr, 0.6, hm_color, 0.4, 0)
    label = "ALTO GRAU / CANCER" if prob >= threshold else "NEGATIVO / BAIXO GRAU"
    color_code = "\033[91m" if prob >= threshold else "\033[92m"  # vermelho / verde
    print(f"\n  {color_code}Predição: {label}  |  P(alto grau) = {prob:.3f}\033[0m")

    show_images_terminal(
        [orig_pil, Image.fromarray(overlay)],
        titles=["Original", "GradCAM Overlay"],
        width_per_image=w_each,
    )


def show_dataset_samples_terminal(
    manifest: pd.DataFrame,
    image_root: str | Path,
    n_per_class: int = 3,
    width_per_image: int = 28,
) -> None:
   
    image_root = Path(image_root)
    for label in sorted(manifest["label"].unique()):
        subset = manifest[manifest["label"] == label]
        sample = subset.sample(min(n_per_class, len(subset)), random_state=42)
        imgs = [image_root / row["image_path"] for _, row in sample.iterrows()]
        print(f"\033[1m  Classe: {label}  ({len(subset)} imagens)\033[0m")
        show_images_terminal(
            imgs,
            titles=[Path(p).name[:width_per_image] for p in imgs],
            width_per_image=width_per_image,
        )

def enable_windows_ansi() -> None:
    """Ativa suporte ANSI e UTF-8 no terminal Windows."""
    import ctypes, os
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        os.system("")
        # força UTF-8 no stdout para suportar caracteres Unicode (═ ▓ ● ★ ▄)
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
