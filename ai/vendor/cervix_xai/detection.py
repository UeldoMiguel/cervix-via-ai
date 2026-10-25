"""Conversão de mapas de saliência em regiões delimitadas (bounding boxes)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .config import CLASS_DISCRIMINATIVE
from .utils import normalize01, to_uint8


def _snap_to_superpixels(mask: np.ndarray, segments: np.ndarray,
                         min_overlap: float = 0.5) -> np.ndarray:
    """Estende/apara a máscara para os superpixels majoritariamente cobertos.

    O mapa convolucional é 12x12 a 384px, então a fronteira bruta de uma região
    é um degrau da grade, não o contorno do tecido. Ancorar nos superpixels faz
    a borda seguir a estrutura real da imagem.
    """
    flat_seg = segments.ravel()
    n_seg = int(flat_seg.max()) + 1
    inside = np.bincount(flat_seg, weights=mask.ravel().astype(np.float32), minlength=n_seg)
    total = np.bincount(flat_seg, minlength=n_seg).astype(np.float32)
    keep = (inside / np.maximum(total, 1.0)) >= min_overlap
    return keep[flat_seg].reshape(mask.shape)


def detect_lesion_regions(
    cam_maps: dict[str, np.ndarray] | np.ndarray,
    roi_mask: np.ndarray | None = None,
    percentile: float = 0.85,
    min_methods: int = 2,
    min_area_frac: float = 0.005,
    max_regions: int = 5,
    border_frac: float = 0.0,
    segments: np.ndarray | None = None,
    score_map: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Uma caixa por lesão, com score próprio.

    Substitui a bbox única do min/max global, que tinha dois defeitos medidos no
    split de teste IARC (37 imagens, EfficientNet-B3):

      1. Ancorava em artefato: 75,7% dos picos do Grad-CAM++ caíam na faixa de
         10% da moldura e 67,6% fora do tecido. Aqui o mapa é mascarado pela
         ROI antes de qualquer limiar.
      2. Uma caixa só, cobrindo 42,6% do quadro em média. Aqui cada componente
         conexo vira uma caixa.

    min_methods: métodos que devem concordar sobre o pixel. >=2 sobe a precisão
        (área marcada cai de 9,4% para 4,3% do quadro); 1 privilegia
        sensibilidade. Métodos agnósticos de classe são ignorados.

    score_map: mapa alternativo para pontuar as regiões — é onde entra a fusão
        com o prior acetobranco. Sem ele, usa a média dos CAMs.

    segments: rótulos SLIC. Presentes, a fronteira das regiões é ajustada a
        eles.

    border_frac: descarta a região se a caixa INTEIRA couber na faixa externa.
        DESLIGADO por padrão. Medido no split de teste (104 regiões): 0.06 não
        descarta nada e 0.10 descarta 8. Sem máscara de localização no IARC não
        há como verificar se essas 8 são artefato ou achado real, e descartar
        7,7% das detecções por heurística não verificável não se sustenta.
    """
    maps = ({"single": cam_maps} if isinstance(cam_maps, np.ndarray)
            else {k: v for k, v in cam_maps.items() if k in CLASS_DISCRIMINATIVE})
    if not maps:
        return []

    h, w = next(iter(maps.values())).shape[:2]

    if roi_mask is None:
        roi = np.ones((h, w), dtype=bool)
    else:
        roi = np.asarray(roi_mask, dtype=bool)
        if roi.shape != (h, w):
            roi = cv2.resize(roi.astype(np.uint8), (w, h),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
    if not roi.any():
        return []

    votes = np.zeros((h, w), dtype=np.int32)
    accum = np.zeros((h, w), dtype=np.float32)
    for cam in maps.values():
        m = np.asarray(cam, dtype=np.float32)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h))
        m = normalize01(m) * roi
        votes += ((m >= float(np.quantile(m[roi], percentile))) & roi).astype(np.int32)
        accum += m
    accum /= float(len(maps))

    if score_map is not None:
        scores = np.asarray(score_map, dtype=np.float32)
        if scores.shape != (h, w):
            scores = cv2.resize(scores, (w, h))
        accum = normalize01(scores) * roi

    needed = min(max(1, min_methods), len(maps))
    mask = ((votes >= needed) & roi)
    if not mask.any():
        return []

    if segments is not None and segments.shape == (h, w):
        snapped = _snap_to_superpixels(mask, segments)
        if snapped.any():
            mask = snapped & roi

    binary = mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    frame_area = float(h * w)
    regions: list[dict[str, Any]] = []

    for label in range(1, n_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area / frame_area < min_area_frac:
            continue
        x0 = int(stats[label, cv2.CC_STAT_LEFT])
        y0 = int(stats[label, cv2.CC_STAT_TOP])
        x1 = x0 + int(stats[label, cv2.CC_STAT_WIDTH])
        y1 = y0 + int(stats[label, cv2.CC_STAT_HEIGHT])

        if border_frac > 0:
            bx, by = w * border_frac, h * border_frac
            if (x1 <= bx) or (x0 >= w - bx) or (y1 <= by) or (y0 >= h - by):
                continue

        comp = labels == label
        vals = accum[comp]
        py, px = np.unravel_index(int(np.argmax(np.where(comp, accum, -np.inf))), accum.shape)
        regions.append({
            "bbox": (x0, y0, x1, y1),
            "score": float(vals.mean()),
            "peak_score": float(vals.max()),
            "area_frac": area / frame_area,
            "peak": (int(px), int(py)),
            "n_methods": int(votes[comp].max()),
        })

    regions.sort(key=lambda r: r["score"], reverse=True)
    return regions[:max_regions]


def annotate_regions_with_acetowhite(
    regions: list[dict[str, Any]],
    acetowhite: np.ndarray,
    white_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Anexa a cada região quanto dela é acetobranca.

    Permite ao leitor separar "o modelo olhou aqui" de "aqui parece lesão".
    """
    score = np.asarray(acetowhite, dtype=np.float32)
    for region in regions:
        x0, y0, x1, y1 = region["bbox"]
        patch = score[y0:y1, x0:x1]
        region["acetowhite_mean"] = float(patch.mean()) if patch.size else float("nan")
        if white_mask is not None:
            wpatch = np.asarray(white_mask, bool)[y0:y1, x0:x1]
            region["acetowhite_coverage"] = float(wpatch.mean()) if wpatch.size else float("nan")
    return regions


#: Vermelho -> laranja -> amarelo, por ordem de confiança.
REGION_COLORS = [(255, 40, 40), (255, 140, 0), (255, 210, 0), (170, 220, 60), (120, 200, 200)]


def draw_regions(
    image_rgb: np.ndarray,
    regions: list[dict[str, Any]],
    show_peak: bool = True,
    show_acetowhite: bool = True,
) -> np.ndarray:
    """Desenha as caixas com posto e score. Região 1 = mais confiável."""
    out = to_uint8(image_rgb).copy()
    thickness = max(2, int(round(min(out.shape[:2]) / 300)))
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, max(0.5, min(out.shape[:2]) / 900)

    for rank, region in enumerate(regions):
        color = REGION_COLORS[min(rank, len(REGION_COLORS) - 1)]
        x0, y0, x1, y1 = region["bbox"]
        cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)

        text = f"{rank + 1}: {region['score']:.2f}"
        white = region.get("acetowhite_coverage")
        if show_acetowhite and white is not None and np.isfinite(white):
            text += f" | AB {white:.0%}"

        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        ty = y0 - 6 if y0 - 6 - th > 0 else y1 + th + 6
        cv2.rectangle(out, (x0, ty - th - 4), (x0 + tw + 6, ty + 4), color, -1)
        cv2.putText(out, text, (x0 + 3, ty), font, scale, (20, 20, 20),
                    max(1, thickness - 1), cv2.LINE_AA)

        if show_peak:
            cv2.drawMarker(out, region["peak"], color, cv2.MARKER_CROSS,
                           markerSize=max(12, thickness * 7), thickness=thickness)
    return out


#: Uma cor fixa por método, para as caixas serem rastreáveis entre painéis.
METHOD_COLORS: dict[str, tuple[int, int, int]] = {
    "gradcam++": (255, 60, 60),
    "scorecam": (60, 200, 255),
    "layercam": (170, 120, 255),
    "gradcam": (255, 170, 60),
    "hirescam": (120, 230, 130),
    "xgradcam": (255, 120, 200),
    "eigencam": (170, 170, 170),
}


def method_color(method: str) -> tuple[int, int, int]:
    return METHOD_COLORS.get(method, (255, 255, 255))


def draw_regions_by_method(
    image_rgb: np.ndarray,
    regions_by_method: dict[str, list[dict[str, Any]]],
    legend: bool = True,
) -> np.ndarray:
    """Desenha as caixas de cada método na sua própria cor, com legenda.

    Permite ver qual área cada método contemplou isoladamente — onde eles se
    sobrepõem é justamente onde a caixa de consenso aparece.
    """
    out = to_uint8(image_rgb).copy()
    h, w = out.shape[:2]
    thickness = max(2, int(round(min(h, w) / 320)))
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, max(0.45, min(h, w) / 1000)

    for method, regions in regions_by_method.items():
        color = method_color(method)
        for rank, region in enumerate(regions):
            x0, y0, x1, y1 = region["bbox"]
            cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)
            cv2.putText(out, f"{method[:9]} {rank + 1}", (x0 + 4, y0 + 18),
                        font, scale * 0.8, color, max(1, thickness - 1), cv2.LINE_AA)

    if legend and regions_by_method:
        pad, box, line_h = 10, 16, 24
        entries = list(regions_by_method.items())
        width = 210
        height = pad * 2 + line_h * len(entries)
        overlay = out.copy()
        cv2.rectangle(overlay, (pad, pad), (pad + width, pad + height), (15, 15, 15), -1)
        out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
        for i, (method, regions) in enumerate(entries):
            y = pad + pad + i * line_h
            cv2.rectangle(out, (pad + 8, y), (pad + 8 + box, y + box),
                          method_color(method), -1)
            cv2.putText(out, f"{method}  ({len(regions)})", (pad + 8 + box + 8, y + box - 2),
                        font, scale * 0.85, (245, 245, 245), 1, cv2.LINE_AA)
    return out


def draw_mask_contour(image_rgb: np.ndarray, mask: np.ndarray,
                      color: tuple[int, int, int] = (255, 220, 0),
                      thickness: int = 2) -> np.ndarray:
    """Desenha só o contorno de uma máscara booleana."""
    out = to_uint8(image_rgb).copy()
    binary = np.asarray(mask, dtype=np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, thickness)
    return out
