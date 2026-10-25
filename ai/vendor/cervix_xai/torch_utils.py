"""Auxiliares de PyTorch compartilhados pelos módulos de explicabilidade."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .config import IMAGENET_MEAN, IMAGENET_STD


def base_module(model: nn.Module) -> nn.Module:
    """Desembrulha DataParallel: hooks em réplicas não disparam."""
    return model.module if isinstance(model, nn.DataParallel) else model


class GradEnabled:
    """Garante que o grafo permita gradientes nas ativações intermediárias.

    Após as --freeze-epochs parte dos parâmetros fica com requires_grad=False;
    sem nenhum tensor upstream exigindo grad, os hooks de backward do CAM nunca
    disparam. Restaura o estado original na saída.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._state: list[tuple[nn.Parameter, bool]] = []

    def __enter__(self) -> nn.Module:
        for p in self.model.parameters():
            self._state.append((p, p.requires_grad))
            p.requires_grad_(True)
        return self.model

    def __exit__(self, *exc: Any) -> None:
        for p, flag in self._state:
            p.requires_grad_(flag)
        self._state.clear()


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Tensor normalizado (1,3,H,W) -> RGB float [0,1] (H,W,3)."""
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(1, 3, 1, 1)
    img = (tensor * std + mean).clamp(0, 1)
    return img[0].permute(1, 2, 0).detach().cpu().numpy()


def free_cuda(tensor: torch.Tensor | None = None) -> None:
    if tensor is None or tensor.device.type == "cuda":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def predict_probability(model: nn.Module, tensor: torch.Tensor) -> float:
    base = base_module(model)
    base.eval()
    with torch.no_grad():
        return float(torch.sigmoid(base(tensor).reshape(-1)[0]).item())
