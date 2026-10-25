"""Integrated Gradients nativo e agregação em superpixels.

Captum não é usado: IG são ~15 linhas de PyTorch. GradientSHAP foi omitido de
propósito — é IG com baselines aleatórias (Dice ~0,96 contra IG), e reportar os
dois como evidências independentes infla o método.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np
import torch
import torch.nn as nn

from .config import IMAGENET_MEAN, IMAGENET_STD
from .torch_utils import GradEnabled, base_module

try:
    from skimage.segmentation import slic as _slic
    HAS_SKIMAGE = True
except ImportError:  # pragma: no cover
    HAS_SKIMAGE = False


def make_baseline(tensor: torch.Tensor, kind: str = "blur") -> torch.Tensor:
    """Baseline do caminho de integração.

    blur  : preserva anatomia de baixa frequência e remove textura fina, então
            a atribuição responde à pergunta certa — que TEXTURA acetobranca
            sustentou a decisão. É o contrafactual plausível em colposcopia.
    black : "ausência de tecido"; implausível, mas é o padrão da literatura e
            serve para medir sensibilidade à baseline.
    mean  : cor média do dataset (zeros no espaço normalizado).
    """
    kind = kind.lower()
    if kind == "blur":
        from torchvision.transforms.functional import gaussian_blur
        return gaussian_blur(tensor, kernel_size=[31, 31], sigma=[11.0, 11.0])
    if kind == "mean":
        return torch.zeros_like(tensor)
    if kind == "black":
        mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=tensor.device).view(1, 3, 1, 1)
        return (torch.zeros_like(tensor) - mean) / std
    raise ValueError(f"Baseline desconhecida: {kind}")


def integrated_gradients(
    model: nn.Module,
    tensor: torch.Tensor,
    baseline: str | torch.Tensor = "blur",
    steps: int = 64,
    positive: bool = True,
    batch: int = 8,
) -> np.ndarray:
    """Integrated Gradients (Sundararajan et al. 2017) — atribuição ASSINADA.

    Mapa 2D (H,W) somado sobre os canais. Positivo sustenta a classe explicada;
    negativo é evidência CONTRA — é o que explica um falso negativo, e nenhum
    CAM fornece.
    """
    base = base_module(model)
    base.eval()
    ref = (make_baseline(tensor, baseline) if isinstance(baseline, str)
           else baseline.to(tensor.device))
    sign = 1.0 if positive else -1.0

    alphas = torch.linspace(0.0, 1.0, steps, device=tensor.device)

    # O tamanho do bloco recua sozinho até caber. O número de passos (`steps`)
    # NÃO muda com isso: ele define a qualidade da integral e mexer nele
    # mudaria o mapa; o bloco é só quantos passos são calculados de uma vez.
    #
    # Sem este recuo, IG simplesmente não roda com EfficientNet-B4 a 384px numa
    # GPU de 6 GB — o backbone sozinho ja ocupa ~5 GB depois do treino, e o
    # bloco de 8 interpolações não cabia no que sobra. O erro era capturado
    # como aviso, então o painel de XAI saía silenciosamente sem a única
    # atribuição ASSINADA que ele tem.
    while True:
        try:
            total = torch.zeros_like(tensor)
            with GradEnabled(base):
                for start in range(0, steps, batch):
                    chunk = alphas[start:start + batch].view(-1, 1, 1, 1)
                    points = (ref + chunk * (tensor - ref)).detach()
                    points = points.requires_grad_(True)
                    outputs = base(points).reshape(-1)
                    grads = torch.autograd.grad(sign * outputs.sum(), points)[0]
                    total = total + grads.sum(dim=0, keepdim=True)
            break
        except torch.OutOfMemoryError:
            if batch <= 1:
                raise
            batch = max(1, batch // 2)
            total = None
            if tensor.is_cuda:
                torch.cuda.empty_cache()

    avg_grad = total / float(steps)
    return ((tensor - ref) * avg_grad).sum(dim=1)[0].detach().cpu().numpy().astype(np.float32)


def occlusion_sensitivity(
    model: nn.Module,
    tensor: torch.Tensor,
    positive: bool = True,
    patch_size: int = 64,
    stride: int = 32,
    batch: int = 32,
) -> np.ndarray:
    """Mapa (H,W) de queda de confiança ao tampar cada região, janela deslizante.

    Complementa os métodos de gradiente/ativação com uma medida DIRETA: tampa
    um bloco por vez com a versão borrada da própria imagem (mesmo contrafactual
    do Integrated Gradients — preserva anatomia de baixo nível, remove textura),
    mede quanto a probabilidade da classe explicada cai. Sem gradiente e sem
    hooks — valida se as regiões que o CAM aponta são de fato NECESSÁRIAS para
    a decisão, não só correlacionadas com ela.

    QUALITATIVO por design, não substitui ROAD como métrica: a janela fixa
    produz blocos que raramente seguem o contorno da lesão, e o custo
    ((H/stride) x (W/stride) forwards) só compensa para poucas imagens — por
    isso fica desligado por padrão no lote e é ligado só nos exemplares e em
    `xai --image` de uma imagem só (ver `XAIConfig.with_occlusion`).
    """
    base = base_module(model)
    base.eval()
    _, _, H, W = tensor.shape
    sign = 1.0 if positive else -1.0
    blurred = make_baseline(tensor, "blur")

    with torch.no_grad():
        baseline_score = float((sign * base(tensor).reshape(-1)[0]).item())

    ys = list(range(0, max(H - patch_size, 0) + 1, stride)) or [0]
    xs = list(range(0, max(W - patch_size, 0) + 1, stride)) or [0]
    coords = [(y, x) for y in ys for x in xs]

    heat = np.zeros((H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(coords), batch):
            chunk = coords[start:start + batch]
            occluded = tensor.repeat(len(chunk), 1, 1, 1).clone()
            for i, (y, x) in enumerate(chunk):
                occluded[i, :, y:y + patch_size, x:x + patch_size] = \
                    blurred[0, :, y:y + patch_size, x:x + patch_size]
            scores = (sign * base(occluded).reshape(-1)).detach().cpu().numpy()
            drops = baseline_score - scores
            for (y, x), drop in zip(chunk, drops):
                heat[y:y + patch_size, x:x + patch_size] += drop
                count[y:y + patch_size, x:x + patch_size] += 1.0

    heat = heat / np.maximum(count, 1.0)
    # So a queda de confianca conta: uma regiao cuja oclusao AUMENTA a
    # confianca nao sustentou a decisao, e misturaria sinais opostos no mesmo
    # mapa de calor (que, diferente do IG, nao e assinado por design).
    return np.clip(heat, a_min=0.0, a_max=None).astype(np.float32)


def superpixels(image_rgb: np.ndarray, n_segments: int = 250,
                compactness: float = 10.0) -> np.ndarray:
    """Rótulos SLIC. Sem scikit-image, cai numa grade regular."""
    from .utils import to_uint8

    img = to_uint8(image_rgb)
    h, w = img.shape[:2]
    if HAS_SKIMAGE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _slic(img, n_segments=n_segments, compactness=compactness,
                         start_label=0).astype(np.int32)
    side = max(1, int(round(np.sqrt(n_segments))))
    ys = np.minimum((np.arange(h) * side) // h, side - 1)
    xs = np.minimum((np.arange(w) * side) // w, side - 1)
    return (ys[:, None] * side + xs[None, :]).astype(np.int32)


def aggregate_superpixels(
    signed_map: np.ndarray,
    image_rgb: np.ndarray,
    n_segments: int = 250,
    segments: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Média da atribuição dentro de cada superpixel.

    IG puro é ruidoso ("sal e pimenta"); agregar em regiões perceptualmente
    coerentes é o que torna o mapa legível para o colposcopista.
    """
    values = np.asarray(signed_map, dtype=np.float32)
    h, w = values.shape
    if segments is None:
        segments = superpixels(image_rgb, n_segments)
    if segments.shape != (h, w):
        segments = cv2.resize(segments, (w, h), interpolation=cv2.INTER_NEAREST)

    flat = segments.ravel()
    n_seg = int(flat.max()) + 1
    sums = np.bincount(flat, weights=values.ravel(), minlength=n_seg)
    counts = np.bincount(flat, minlength=n_seg).astype(np.float32)
    means = sums / np.maximum(counts, 1.0)
    return means[flat].reshape(h, w).astype(np.float32), segments
