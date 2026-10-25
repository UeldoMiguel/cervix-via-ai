"""Utilitários de array, imagem e serialização."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def load_rgb(image_path: str | Path) -> np.ndarray:
    """Lê um arquivo de imagem como array RGB uint8, para painéis de figura."""
    with Image.open(image_path) as img:
        return np.asarray(img.convert("RGB"))


def normalize01(array: np.ndarray) -> np.ndarray:
    """Normaliza para [0, 1]; devolve zeros se o mapa for constante."""
    arr = np.asarray(array, dtype=np.float32)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / (hi - lo)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Converte para RGB uint8, aceitando float [0,1], grayscale ou RGBA."""
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = np.clip(img * 255 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img


def resize_to(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Redimensiona (h, w) se necessário. shape = (altura, largura)."""
    h, w = shape
    arr = np.asarray(array, dtype=np.float32)
    return arr if arr.shape[:2] == (h, w) else cv2.resize(arr, (w, h))


def resize_from_letterbox(square_map: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Traz um mapa calculado sobre a entrada LETTERBOXED do modelo (quadrado
    `image_size x image_size`, com tarjas cinza de `RedimensionarComLetterbox`
    em `cervix/data/transforms.py`) de volta para o tamanho ORIGINAL da
    imagem (`orig_h x orig_w`, tipicamente 600x800 neste acervo).

    BUG que isto corrige: todo o código de explicabilidade fazia
    `cv2.resize(mapa, (w, h))` direto do quadrado para o retangulo original,
    esticando as TARJAS DE PADDING junto com o conteúdo real -- o
    equivalente a esticar uma foto com barras pretas sem cortar as barras
    primeiro. Isso desloca sistematicamente todo mapa (Grad-CAM, Score-CAM,
    Integrated Gradients, oclusão) na mesma direção em TODA imagem, porque
    todas as imagens do acervo têm a mesma proporção 4:3 e passam pelo
    mesmo letterbox -- exatamente o padrão relatado (atenção sempre puxada
    para o mesmo canto). O antigo fallback de bounding box já tinha o
    sintoma documentado (`legacy_gradcam.py`: "ancorava no canto em 67,6%
    dos casos"), mas a correção na época só trocou a CAIXA por
    `detect_lesion_regions`, sem corrigir o MAPA de calor que a alimenta.

    A correção espelha exatamente a matemática de `RedimensionarComLetterbox`:
    primeiro recorta a subregião real (sem as tarjas) de dentro do quadrado,
    só depois redimensiona essa subregião para o tamanho original.
    """
    square_map = np.asarray(square_map, dtype=np.float32)
    lado = square_map.shape[0]
    escala = lado / max(orig_w, orig_h)
    largura_real = max(1, round(orig_w * escala))
    altura_real = max(1, round(orig_h * escala))
    esquerda = (lado - largura_real) // 2
    topo = (lado - altura_real) // 2
    conteudo = square_map[topo:topo + altura_real, esquerda:esquerda + largura_real]
    return cv2.resize(conteudo, (orig_w, orig_h))


def overlay_heatmap(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Sobrepõe um mapa [0,1] sobre a imagem."""
    img = to_uint8(image_rgb)
    hm = resize_to(heatmap, img.shape[:2])
    hm_u8 = (np.clip(hm, 0, 1) * 255).astype(np.uint8)
    hm_color = cv2.cvtColor(cv2.applyColorMap(hm_u8, colormap), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 1.0 - alpha, hm_color, alpha, 0)


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)
