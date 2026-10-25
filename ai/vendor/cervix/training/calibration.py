"""Temperature scaling pos-treino."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def _calibrate_temperature(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    
    model.eval()
    logits_list, targets_list = [], []
    with torch.no_grad():
        for imgs, tgts, _ in val_loader:
            logits_list.append(model(imgs.to(device)).squeeze(1))
            targets_list.append(tgts.to(device))
    logits_all  = torch.cat(logits_list).detach()
    targets_all = torch.cat(targets_list).float().detach()

    temperature = nn.Parameter(torch.ones(1, device=device))
    optimizer   = torch.optim.LBFGS([temperature], lr=0.01, max_iter=100)

    def _step():
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits_all / temperature.clamp(min=1e-3), targets_all
        )
        loss.backward()
        return loss

    optimizer.step(_step)
    T = float(temperature.item())
    T = max(0.1, min(T, 10.0))
    print(f"  Temperature scaling: T = {T:.4f}")
    return T
