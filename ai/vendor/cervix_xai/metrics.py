"""Concordância entre métodos, fidelidade (ROAD) e incerteza conformal."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn

from .targets import BinaryLogitTarget
from .torch_utils import base_module
from .utils import normalize01

try:
    from pytorch_grad_cam.metrics.road import (
        ROADLeastRelevantFirstAverage, ROADMostRelevantFirstAverage,
    )
    HAS_ROAD = True
except ImportError:  # pragma: no cover
    HAS_ROAD = False


def dice_score(
    map_a: np.ndarray,
    map_b: np.ndarray,
    threshold: float = 0.5,
    mode: str = "value",
) -> float:
    """Dice entre as regiões salientes de dois mapas.

    mode='value'      binariza em >= threshold do mapa normalizado [0,1].
    mode='percentile' binariza no top (1-threshold) — mais justo ao comparar
                      métodos com dinâmicas diferentes.
    """
    a = normalize01(map_a)
    b = normalize01(map_b)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))

    if mode == "percentile":
        mask_a = a >= np.quantile(a, threshold)
        mask_b = b >= np.quantile(b, threshold)
    else:
        mask_a, mask_b = a >= threshold, b >= threshold

    denom = int(mask_a.sum()) + int(mask_b.sum())
    return float(2.0 * np.logical_and(mask_a, mask_b).sum() / denom) if denom else 0.0


def consensus_map(maps: Sequence[np.ndarray]) -> np.ndarray:
    """Média dos mapas normalizados. Aceita mapas de modelos diferentes.

    Concordância entre ARQUITETURAS é argumento de validade mais forte que
    concordância entre métodos: se o Grad-CAM++ do B3 e o do ConvNeXt-Tiny
    apontam a mesma região, o achado é independente tanto do caminho do
    gradiente quanto do viés indutivo da rede.
    """
    valid = [normalize01(m) for m in maps if m is not None]
    if not valid:
        raise ValueError("Nenhum mapa válido fornecido.")
    shape = valid[0].shape
    resized = [m if m.shape == shape else cv2.resize(m, (shape[1], shape[0]))
               for m in valid]
    return normalize01(np.mean(np.stack(resized, axis=0), axis=0))


def road_scores(
    model: nn.Module,
    tensor: torch.Tensor,
    cam_map: np.ndarray,
    positive: bool = True,
    percentiles: Sequence[int] = (20, 40, 60, 80),
) -> dict[str, float]:
    """ROAD (Rong et al. 2022) — MoRF e LeRF.

    Preferida a deletion/insertion porque a imputação por vizinhança evita o
    artefato fora-da-distribuição de pintar regiões de preto, que em imagem
    médica contamina a métrica.

    A biblioteca devolve (score_depois - score_antes), então ambos tendem a ser
    negativos. O que importa é o contraste:
        road_gap = lerf - morf   -> quanto maior, mais fiel o mapa.
    """
    nan = {"morf": float("nan"), "lerf": float("nan"), "road_gap": float("nan")}
    if not HAS_ROAD:
        return nan

    base = base_module(model)
    h, w = tensor.shape[-2:]
    cam = np.asarray(cam_map, dtype=np.float32)
    if cam.shape != (h, w):
        cam = cv2.resize(cam, (w, h))
    cams = normalize01(cam)[None, ...]
    targets = [BinaryLogitTarget(positive)]

    try:
        morf = ROADMostRelevantFirstAverage(percentiles=list(percentiles))(
            tensor, cams, targets, base)
        lerf = ROADLeastRelevantFirstAverage(percentiles=list(percentiles))(
            tensor, cams, targets, base)
        morf_v, lerf_v = float(np.mean(morf)), float(np.mean(lerf))
    except Exception as exc:  # pragma: no cover
        print(f"    Aviso: ROAD falhou ({type(exc).__name__}: {exc})")
        return nan

    return {"morf": morf_v, "lerf": lerf_v, "road_gap": lerf_v - morf_v}


# ---------------------------------------------------------------------------
# Predição conformal
# ---------------------------------------------------------------------------

class ConformalBinary:
    """Split conformal prediction para a saída binária calibrada.

    Em vez de um limiar solto, devolve um CONJUNTO de rótulos com cobertura
    garantida em 1-alpha, sob a única hipótese de trocabilidade entre
    calibração e teste. Três desfechos possíveis:

        {alto grau}            -> confiante em positivo
        {negativo}             -> confiante em negativo
        {negativo, alto grau}  -> ABSTENÇÃO: o caso precisa de leitura humana

    É a forma honesta de reportar incerteza num modelo com sensibilidade de
    teste 0,545: em vez de forçar uma resposta, ele declara quando não sabe.
    """

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = float(alpha)
        self.qhat: float | None = None
        self.n_calibration = 0

    def calibrate(self, probabilities: np.ndarray, targets: np.ndarray) -> "ConformalBinary":
        probs = np.asarray(probabilities, dtype=float).ravel()
        ys = np.asarray(targets, dtype=int).ravel()
        if probs.size != ys.size or probs.size == 0:
            raise ValueError("Calibração exige vetores não vazios do mesmo tamanho.")

        # score de não-conformidade: 1 - probabilidade atribuida a classe verdadeira
        scores = np.where(ys == 1, 1.0 - probs, probs)
        n = scores.size
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.qhat = float(np.quantile(scores, level, method="higher"))
        self.n_calibration = int(n)
        return self

    def predict_set(self, probability: float) -> list[int]:
        if self.qhat is None:
            raise RuntimeError("Chame calibrate() antes de predict_set().")
        p = float(probability)
        labels = []
        if p >= 1.0 - self.qhat:
            labels.append(1)
        if 1.0 - p >= 1.0 - self.qhat:
            labels.append(0)
        return sorted(labels)

    def describe(self, probability: float) -> dict[str, object]:
        labels = self.predict_set(probability)
        if labels == [1]:
            verdict = "alto_grau"
        elif labels == [0]:
            verdict = "negativo"
        elif len(labels) == 2:
            verdict = "indeterminado"
        else:
            verdict = "fora_de_distribuicao"
        return {
            "conformal_set": labels,
            "conformal_verdict": verdict,
            "conformal_alpha": self.alpha,
            "conformal_qhat": self.qhat,
        }

    def evaluate(self, probabilities: np.ndarray, targets: np.ndarray) -> dict[str, float]:
        """Cobertura empírica e tamanho médio do conjunto."""
        probs = np.asarray(probabilities, dtype=float).ravel()
        ys = np.asarray(targets, dtype=int).ravel()
        sets = [self.predict_set(p) for p in probs]
        covered = [int(y in s) for y, s in zip(ys, sets)]
        sizes = [len(s) for s in sets]
        return {
            "coverage": float(np.mean(covered)),
            "target_coverage": 1.0 - self.alpha,
            "mean_set_size": float(np.mean(sizes)),
            "abstention_rate": float(np.mean([s == 2 for s in sizes])),
            "empty_rate": float(np.mean([s == 0 for s in sizes])),
        }
