"""Passo de treino: mixup e uma epoca."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

def mixup_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor]:
    
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    idx = torch.randperm(images.size(0), device=images.device)
    return (lam * images + (1 - lam) * images[idx],
            lam * targets + (1 - lam) * targets[idx])


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    epochs: int,
    mixup_alpha: float = 0.4,
    acumulacao: int = 1,
) -> float:
    model.train()
    running_loss = 0.0
    count = 0
    bar = tqdm(loader, desc=f"Treino {epoch + 1}/{epochs}", leave=False)
    optimizer.zero_grad(set_to_none=True)
    n_lotes = len(bar)
    for passo, (images, targets, _) in enumerate(bar, start=1):
        images, targets = images.to(device), targets.to(device)
        if mixup_alpha > 0:
            # Mixup DENTRO do micro-lote. Com acumulação isto significa
            # misturar entre 4 amostras em vez de 16 — menos pares possíveis,
            # logo menos variedade de mistura. É o preço de caber na GPU, e é
            # menor que o de reduzir o lote efetivo, que mudaria a trajetória
            # do otimizador.
            images, targets = mixup_batch(images, targets, alpha=mixup_alpha)
        logits = model(images).squeeze(1)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Logits inválidos na época {epoch + 1}")
        loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss inválida na época {epoch + 1}: {loss.item()}")
        # Divide pela acumulação: os gradientes de `acumulacao` micro-lotes
        # SOMAM, e sem isto o gradiente efetivo ficaria `acumulacao` vezes
        # maior — o mesmo que multiplicar a taxa de aprendizado sem querer.
        (loss / acumulacao).backward()
        if passo % acumulacao == 0 or passo == n_lotes:
            # Recorte DEPOIS de acumular: recortar cada micro-lote limitaria
            # cada parcela, e não o gradiente do lote efetivo, que é o que a
            # norma máxima deveria governar.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        bs = images.size(0)
        running_loss += float(loss.item()) * bs
        count += bs
        bar.set_postfix(loss=f"{loss.item():.4f}")
    return running_loss / max(count, 1)
