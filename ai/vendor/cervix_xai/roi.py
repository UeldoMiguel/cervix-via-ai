"""Região de interesse: o campo de tecido cervical."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .utils import normalize01, to_uint8


def estimate_cervix_roi(
    image_rgb: np.ndarray,
    min_fraction: float = 0.05,
    margin: float = 0.03,
    hue_tolerance: int = 25,
) -> np.ndarray:
    """Máscara automática aproximada do campo de tecido cervical.

    Heurística: tecido tem saturação e brilho moderados; espéculo metálico é
    dessaturado, bordas do campo e paredes em sombra são escuras.

    O filtro de matiz usa distância ao matiz DOMINANTE da própria imagem, não
    uma faixa fixa. Medido nas imagens IARC: um reflexo ciano isolado
    (case_136, H=95 num quadro de mediana 164) é outlier e sai; já um cast
    verde global (case_200, 63% do quadro em verde, matiz do canto igual ao do
    centro) não é artefato e sobrevive — um filtro de matiz absoluto mataria a
    ROI dessa imagem inteira.

    Não usa casco convexo: o casco engolia cantos e reflexos que são
    componentes separados do tecido.

    Aproximação. Para a dissertação, a máscara manual (--roi-mask) é mais
    defensável do que esta heurística.
    """
    img = to_uint8(image_rgb)
    h, w = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0].astype(np.int32), hsv[..., 1], hsv[..., 2]
    base = (sat > 40) & (val > 40) & (val < 250)

    if hue_tolerance > 0 and base.any():
        counts = np.bincount(hue[base], minlength=180).astype(np.float32)
        smooth = cv2.GaussianBlur(np.tile(counts, 3)[None, :], (21, 1), 0)[0][180:360]
        dominant = int(np.argmax(smooth))
        delta = np.abs(hue - dominant)
        base &= np.minimum(delta, 180 - delta) <= hue_tolerance

    mask = base.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            mask = np.zeros((h, w), np.uint8)
            cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1,
                             color=1, thickness=cv2.FILLED)

    if margin > 0 and mask.any():
        k = max(3, int(round(min(h, w) * margin)) | 1)
        eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        if eroded.sum() >= min_fraction * h * w:
            mask = eroded

    fraction = float(mask.sum()) / float(h * w)
    if fraction < min_fraction or fraction > 0.98:
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.40), int(h * 0.40)), 0, 0, 360, 1, -1)
    return mask.astype(bool)


def load_roi_mask(path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    """Carrega máscara manual de ROI e ajusta ao tamanho da imagem.

    Aceita:
      - imagem (png/jpg/bmp/tif): qualquer pixel > 127 conta como tecido;
      - .npy: array booleano ou numérico (>0 conta como tecido).

    Interpolação por vizinho mais próximo — a máscara é binária, e interpolar
    linearmente criaria valores intermediários sem significado.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Máscara de ROI não encontrada: {path}")

    if path.suffix.lower() == ".npy":
        mask = np.load(path)
        binary = (np.asarray(mask) > 0)
    else:
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise ValueError(f"Não foi possível ler a máscara: {path}")
        binary = raw > 127

    h, w = shape
    if binary.shape[:2] != (h, w):
        binary = cv2.resize(binary.astype(np.uint8), (w, h),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
    if not binary.any():
        raise ValueError(f"Máscara de ROI vazia: {path}")
    return binary


def resolve_roi(
    image_rgb: np.ndarray,
    roi_mask: np.ndarray | str | Path | None = None,
    margin: float = 0.03,
    hue_tolerance: int = 25,
) -> tuple[np.ndarray, str]:
    """Devolve (máscara, origem). origem ∈ {'manual', 'automatica'}."""
    h, w = np.asarray(image_rgb).shape[:2]
    if roi_mask is None:
        return estimate_cervix_roi(image_rgb, margin=margin,
                                   hue_tolerance=hue_tolerance), "automatica"
    if isinstance(roi_mask, (str, Path)):
        return load_roi_mask(roi_mask, (h, w)), "manual"
    mask = np.asarray(roi_mask, dtype=bool)
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask, "manual"


def find_roi_mask_for(image_path: str | Path, roi_dir: str | Path | None) -> Path | None:
    """Procura, em roi_dir, uma máscara com o mesmo nome-base da imagem."""
    if roi_dir is None:
        return None
    stem = Path(image_path).stem
    for suffix in (".png", ".npy", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        candidate = Path(roi_dir) / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def roi_leakage(heatmap: np.ndarray, roi_mask: np.ndarray) -> float:
    """Fração da atenção total que cai FORA da ROI.

    Valores altos indicam apoio em espéculo, bordas do campo ou paredes
    vaginais — shortcut learning, não achado clínico.
    """
    hm = normalize01(heatmap)
    mask = np.asarray(roi_mask, dtype=bool)
    if mask.shape != hm.shape:
        mask = cv2.resize(mask.astype(np.uint8), (hm.shape[1], hm.shape[0])).astype(bool)
    total = float(hm.sum())
    return float(hm[~mask].sum() / total) if total > 0 else float("nan")
