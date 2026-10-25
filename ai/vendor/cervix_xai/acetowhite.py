"""Segmentação do epitélio acetobranco por colorimetria CIELAB.

Motivação: o CAM diz ONDE o modelo olhou, mas não se aquilo se parece com uma
lesão. O acetobranco tem assinatura colorimétrica explícita — após o ácido
acético o epitélio alterado fica opaco e esbranquiçado contra o epitélio
escamoso rosado. Em CIELAB isso é claridade (L*) alta com croma (C*) baixo.

Isso não é aprendido: é um critério clínico declarado, calculado por imagem, e
por isso auditável. Serve para dois fins:
  1. prior de fusão, para as caixas cairem só onde há evidência do modelo E
     aparência acetobranca;
  2. medida independente do modelo, que pode ser correlacionada com o rótulo.

Os escores são RELATIVOS à distribuição de tecido dentro da ROI de cada imagem
— colposcópios variam muito em iluminação e balanço de branco, então um limiar
absoluto de L* não se transfere entre equipamentos.

RESULTADO NEGATIVO, medido no split de teste IARC (37 imagens, Mann-Whitney):
nenhum destes descritores separa alto grau de negativo/baixo grau.

    acetowhite_fraction      neg 0,428  pos 0,455   p=0,417
    acetowhite_mean          neg 0,440  pos 0,399   p=0,276
    acetowhite_p90           neg 0,622  pos 0,579   p=0,238
    acetowhite_largest_frac  neg 0,314  pos 0,362   p=0,203

A explicação é clínica e não surpreende: TODAS as imagens do banco são
pós-ácido acético, e metaplasia imatura e lesões de baixo grau também
embranquecem. O que separa baixo de alto grau não é a PRESENÇA de acetobranco,
mas suas características — densidade, opacidade, nitidez da margem, mosaico e
pontilhado. Este módulo captura apenas a presença.

Consequência prática: use estes mapas para LOCALIZAR e descrever epitélio
acetobranco, nunca como evidência de gravidade, e não os reporte como preditor.
"""

from __future__ import annotations

import cv2
import numpy as np

from .utils import normalize01, to_uint8

#: 1.4826 * MAD estima o desvio-padrão de uma normal de forma robusta.
_MAD_TO_SIGMA = 1.4826


def _robust_z(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """z-score robusto (mediana/MAD) de `values` face à distribuição `reference`."""
    median = float(np.median(reference))
    mad = float(np.median(np.abs(reference - median)))
    scale = _MAD_TO_SIGMA * mad
    if scale < 1e-6:
        scale = float(reference.std()) or 1.0
    return (values - median) / scale


def acetowhite_map(
    image_rgb: np.ndarray,
    roi_mask: np.ndarray | None = None,
    chroma_weight: float = 1.0,
    smooth_sigma: float = 2.0,
) -> np.ndarray:
    """Mapa contínuo [0,1] de aparência acetobranca.

    score = z(L*) - chroma_weight * z(C*)

    Alto onde o pixel é mais claro E menos saturado que o tecido típico da
    própria imagem. Fora da ROI o mapa é zerado.
    """
    img = to_uint8(image_rgb)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    chroma = np.sqrt(a * a + b * b)

    h, w = lightness.shape
    if roi_mask is None:
        roi = np.ones((h, w), dtype=bool)
    else:
        roi = np.asarray(roi_mask, dtype=bool)
        if roi.shape != (h, w):
            roi = cv2.resize(roi.astype(np.uint8), (w, h),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
    if not roi.any():
        return np.zeros((h, w), dtype=np.float32)

    score = (_robust_z(lightness, lightness[roi])
             - chroma_weight * _robust_z(chroma, chroma[roi]))
    if smooth_sigma > 0:
        score = cv2.GaussianBlur(score, (0, 0), smooth_sigma)

    score = np.where(roi, score, score[roi].min())
    return (normalize01(score) * roi).astype(np.float32)


def acetowhite_mask(
    acetowhite: np.ndarray,
    roi_mask: np.ndarray | None = None,
    method: str = "otsu",
    percentile: float = 0.80,
) -> np.ndarray:
    """Binariza o mapa acetobranco dentro da ROI.

    otsu       : limiar automático sobre a distribuição do tecido.
    percentile : mantém a fração mais branca (mais previsível entre imagens).
    """
    score = np.asarray(acetowhite, dtype=np.float32)
    roi = (np.ones(score.shape, bool) if roi_mask is None
           else np.asarray(roi_mask, dtype=bool))
    if not roi.any():
        return np.zeros(score.shape, dtype=bool)

    inside = score[roi]
    if method == "otsu":
        u8 = (normalize01(inside) * 255).astype(np.uint8)
        cut, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        lo, hi = float(inside.min()), float(inside.max())
        threshold = lo + (cut / 255.0) * (hi - lo)
    else:
        threshold = float(np.quantile(inside, percentile))
    return (score >= threshold) & roi


def acetowhite_stats(
    image_rgb: np.ndarray,
    roi_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Descritores independentes do modelo, para correlacionar com o rótulo."""
    score = acetowhite_map(image_rgb, roi_mask)
    roi = (np.ones(score.shape, bool) if roi_mask is None
           else np.asarray(roi_mask, dtype=bool))
    mask = acetowhite_mask(score, roi)
    inside = score[roi] if roi.any() else score.ravel()

    stats = {
        "acetowhite_fraction": float(mask.sum() / max(roi.sum(), 1)),
        "acetowhite_mean": float(inside.mean()),
        "acetowhite_p90": float(np.quantile(inside, 0.90)),
    }

    # Compacidade da maior placa: lesões de alto grau tendem a placas densas e
    # coesas, não pontilhado difuso.
    binary = mask.astype(np.uint8)
    n_labels, _, comp_stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels > 1:
        areas = comp_stats[1:, cv2.CC_STAT_AREA]
        stats["acetowhite_largest_frac"] = float(areas.max() / max(roi.sum(), 1))
        stats["acetowhite_n_plaques"] = int((areas >= 0.001 * roi.sum()).sum())
    else:
        stats["acetowhite_largest_frac"] = 0.0
        stats["acetowhite_n_plaques"] = 0
    return stats


def fuse_with_cam(
    cam_map: np.ndarray,
    acetowhite: np.ndarray,
    weight: float = 0.5,
) -> np.ndarray:
    """Média geométrica ponderada entre atenção do modelo e aparência clínica.

        fusao = cam^(1-w) * acetobranco^w

    A média geométrica exige que AMBOS os termos sejam altos — se qualquer um
    for ~0 a fusão vai a ~0. É o comportamento desejado para precisão: uma
    região só é marcada quando o modelo olhou para ela E ela parece
    acetobranca. Com w=0 recupera-se o CAM puro.
    """
    cam = normalize01(cam_map)
    white = normalize01(acetowhite)
    if white.shape != cam.shape:
        white = cv2.resize(white, (cam.shape[1], cam.shape[0]))
    w = float(np.clip(weight, 0.0, 1.0))
    fused = (cam + 1e-6) ** (1.0 - w) * (white + 1e-6) ** w
    return normalize01(fused)
