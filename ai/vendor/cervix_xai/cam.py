"""Mapas de ativação de classe (CAM) para as arquiteturas do build_model."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ALL_METHODS, CLASS_AGNOSTIC, XAIConfig
from .targets import BinaryLogitTarget
from .torch_utils import GradEnabled, base_module
from .utils import normalize01

try:
    from pytorch_grad_cam import (
        EigenCAM, GradCAM, GradCAMPlusPlus, HiResCAM, LayerCAM, ScoreCAM, XGradCAM,
    )
    HAS_GRADCAM_LIB = True
except ImportError:  # pragma: no cover
    HAS_GRADCAM_LIB = False


def _registry() -> dict[str, Any]:
    if not HAS_GRADCAM_LIB:
        raise ImportError("pytorch-grad-cam não instalado.  pip install grad-cam")
    return {
        "gradcam": GradCAM,
        "gradcam++": GradCAMPlusPlus,
        "scorecam": ScoreCAM,
        "eigencam": EigenCAM,
        "layercam": LayerCAM,
        "xgradcam": XGradCAM,
        "hirescam": HiResCAM,
    }


def available_methods() -> tuple[str, ...]:
    return ALL_METHODS


def parse_methods(spec: str | Sequence[str]) -> tuple[str, ...]:
    """Aceita 'gradcam++,scorecam' ou ('gradcam++', 'scorecam')."""
    items = ([s.strip().lower() for s in spec.split(",") if s.strip()]
             if isinstance(spec, str) else
             [str(s).strip().lower() for s in spec])
    unknown = [m for m in items if m not in ALL_METHODS]
    if unknown:
        raise ValueError(f"Método(s) desconhecido(s): {unknown}. Disponíveis: {list(ALL_METHODS)}")
    return tuple(items)


def target_layers_for(
    model: nn.Module,
    architecture: str,
    pyramid: bool = False,
) -> list[nn.Module]:
    """Camadas-alvo do CAM.

    pyramid=True devolve estágios intermediários + final, para LayerCAM. É a
    única forma de recuperar resolução espacial: as arquiteturas do
    build_model têm stride total 32x e terminam em 12x12 a 384px, então trocar
    de arquitetura não resolve.

    Transformers (Swin, MaxViT, CoAtNet) emitem TOKENS, não mapas de canal —
    ver `reshape_para_cam`, sem o qual o mapa de calor sai sem sentido.
    """
    base = base_module(model)
    if architecture == "resnet34":
        stages = [base.layer2[-1], base.layer3[-1], base.layer4[-1]]
    elif architecture.startswith("efficientnet"):
        feats = base.features
        stages = [feats[3], feats[5], feats[len(feats) - 1]]
    elif architecture.startswith("convnext"):
        feats = base.features
        stages = [feats[3], feats[5], feats[len(feats) - 1][-1]]
    elif architecture.startswith("densenet"):
        feats = base.features
        # A última camada do DenseNet é um BatchNorm (norm5); é ela que carrega
        # o mapa final antes do pooling global.
        stages = [feats.denseblock2, feats.denseblock3, feats[len(feats) - 1]]
    elif architecture.startswith("mobilenet"):
        feats = base.features
        stages = [feats[len(feats) // 3], feats[2 * len(feats) // 3],
                  feats[len(feats) - 1]]
    elif architecture.startswith("swin"):
        feats = base.features
        # Swin do torchvision guarda (B, H, W, C): o alvo é a norma do último
        # bloco, e o reshape acontece em `reshape_para_cam`.
        stages = [feats[3][-1].norm1, feats[5][-1].norm1, feats[len(feats) - 1][-1].norm1]
    elif architecture.startswith("maxvit"):
        blocos = base.blocks
        stages = [blocos[0], blocos[len(blocos) // 2], blocos[len(blocos) - 1]]
    elif architecture.startswith("coatnet"):
        interno = getattr(base, "backbone", base)
        estagios = getattr(interno, "stages", None)
        if estagios is None:
            raise ValueError(f"XAI não suportado para arquitetura: {architecture}")
        stages = [estagios[1], estagios[2], estagios[len(estagios) - 1]]
    else:
        raise ValueError(f"XAI não suportado para arquitetura: {architecture}")
    return stages if pyramid else [stages[-1]]


def reshape_para_cam(architecture: str):
    """`reshape_transform` do pytorch-grad-cam, ou None se não for preciso.

    O pytorch-grad-cam espera ativações no formato (B, C, H, W). O Swin do
    torchvision entrega (B, H, W, C) e o CoAtNet pode entregar tokens
    achatados. Sem converter, o mapa de calor sai com eixos trocados — e o
    resultado PARECE um mapa válido, só que descreve outra coisa. Este é o
    tipo de erro que não levanta exceção nenhuma.
    """
    if architecture.startswith("swin"):
        def _swin(tensor):
            # (B, H, W, C) -> (B, C, H, W)
            return tensor.permute(0, 3, 1, 2) if tensor.dim() == 4 else tensor
        return _swin
    if architecture.startswith("coatnet"):
        def _coatnet(tensor):
            if tensor.dim() == 4:
                # timm já entrega (B, C, H, W) nos estágios convolucionais
                return tensor
            # (B, N, C) com N = H*W quadrado
            b, n, c = tensor.shape
            lado = int(round(n ** 0.5))
            return tensor.reshape(b, lado, lado, c).permute(0, 3, 1, 2)
        return _coatnet
    return None


def _run(cam_cls, base, layers, tensor, targets, aug_smooth, eigen_smooth,
         batch_size, reshape=None):
    if reshape is not None:
        cam = cam_cls(model=base, target_layers=layers, reshape_transform=reshape)
    else:
        cam = cam_cls(model=base, target_layers=layers)
    try:
        cam.batch_size = batch_size
        return cam(input_tensor=tensor, targets=targets,
                   aug_smooth=aug_smooth, eigen_smooth=eigen_smooth)
    finally:
        for handle in getattr(getattr(cam, "activations_and_grads", None), "handles", []):
            handle.remove()


def compute_cam(
    model: nn.Module,
    architecture: str,
    tensor: torch.Tensor,
    method: str = "gradcam++",
    positive: bool = True,
    config: XAIConfig | None = None,
    eigen_smooth: bool = False,
) -> np.ndarray:
    """Mapa CAM normalizado em [0,1], no tamanho do tensor de entrada.

    Em OutOfMemory na GPU, refaz em CPU automaticamente.
    """
    cfg = config or XAIConfig()
    method = method.lower()
    registry = _registry()
    if method not in registry:
        raise ValueError(f"Método desconhecido: {method}")

    layers = target_layers_for(model, architecture, pyramid=(method == "layercam"))
    cam_cls = registry[method]
    targets = None if method in CLASS_AGNOSTIC else [BinaryLogitTarget(positive)]

    base = base_module(model)
    base.eval()
    out_h, out_w = int(tensor.shape[-2]), int(tensor.shape[-1])

    work = tensor
    if method == "scorecam" and max(out_h, out_w) > cfg.scorecam_max_side:
        work = F.interpolate(tensor, size=(cfg.scorecam_max_side,) * 2,
                             mode="bilinear", align_corners=False)

    with GradEnabled(base):
        try:
            grayscale = _run(cam_cls, base, layers, work, targets,
                             cfg.aug_smooth, eigen_smooth, cfg.scorecam_batch,
                             reshape_para_cam(architecture))
        except torch.OutOfMemoryError:
            if work.device.type != "cuda":
                raise
            print(f"    {method}: sem memória na GPU — refazendo em CPU (lento)")
            torch.cuda.empty_cache()
            original = next(base.parameters()).device
            try:
                base.to("cpu")
                grayscale = _run(cam_cls, base, layers, work.cpu(), targets,
                                 cfg.aug_smooth, eigen_smooth, cfg.scorecam_batch)
            finally:
                base.to(original)
                torch.cuda.empty_cache()

    cam_map = normalize01(grayscale[0])
    if cam_map.shape != (out_h, out_w):
        cam_map = cv2.resize(cam_map, (out_w, out_h))
    return cam_map


def directional_sanity_check(
    model: nn.Module,
    architecture: str,
    tensor: torch.Tensor,
    method: str = "gradcam++",
    config: XAIConfig | None = None,
) -> float:
    """Dice entre o mapa da classe+ e o da classe−.

    Confirma que o BinaryLogitTarget direciona a explicação. Referência medida
    neste pipeline: 0,19-0,21. Falha acima de 0,50.
    """
    from .metrics import dice_score

    pos = compute_cam(model, architecture, tensor, method, positive=True, config=config)
    neg = compute_cam(model, architecture, tensor, method, positive=False, config=config)
    return dice_score(pos, neg)
