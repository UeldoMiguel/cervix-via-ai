"""Construcao dos DataLoaders por split."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler

from .dataset import CervixImageDataset
from .transforms import build_transforms


class BalancedBatchSampler(Sampler[list[int]]):
    """Garante o MESMO número de positivos e negativos em CADA lote.

    A classe minoritária é reamostrada COM reposição dentro do epoch (ela
    tem menos casos que a majoritária, então precisa aparecer mais de uma
    vez para preencher todos os lotes). Isso, combinado com a augmentation
    aleatória já existente no `transform` de treino, funciona também como
    balanceamento "via augmentation": a cada vez que um caso minoritário é
    redesenhado no mesmo epoch, ele passa pela pipeline de novo e sai com
    um recorte/jitter diferente -- não é a mesma imagem duplicada, é uma
    vista aumentada nova.

    BÔNUS MEDIDO NESTE PROJETO: isto também resolve o problema de
    micro-lote da `TverskyLoss` (ver docstring em `models/losses.py`) --
    lá, com micro-lote pequeno e amostragem aleatória comum, vários
    micro-lotes acabavam sem NENHUM positivo, o que dava um gradiente de
    altíssima variância. Com todo micro-lote garantidamente equilibrado,
    esse problema específico deixa de existir.

    ATENÇÃO -- "MESMO BOTÃO DUAS VEZES": isto já corrige o desbalanceamento
    de classes na COMPOSIÇÃO do lote (a proporção deixa de ser a natural
    negativos/positivos e passa a ser sempre 50/50). Se `pos_weight`
    continuar calculado pela razão NATURAL do acervo, a perda estaria
    corrigindo o MESMO desequilíbrio uma SEGUNDA vez -- por isso
    `train_model`/`cross_validate` zeram a base do `pos_weight` para 1,0
    (mantendo só um `pos_weight_multiplier` explícito, se o usuário pedir)
    quando este sampler está ativo.
    """

    def __init__(self, targets, batch_size: int, seed: int = 0):
        self.targets = np.asarray(targets)
        self.pos_idx = np.flatnonzero(self.targets == 1)
        self.neg_idx = np.flatnonzero(self.targets == 0)
        if len(self.pos_idx) == 0 or len(self.neg_idx) == 0:
            raise ValueError(
                "BalancedBatchSampler precisa de pelo menos 1 caso de cada "
                "classe no split de treino.")
        self.k = max(1, batch_size // 2)
        # Um epoch "completo" cobre a classe MAIORITÁRIA uma vez (com
        # reposição, então a cobertura é aproximada, não exata).
        maior = max(len(self.pos_idx), len(self.neg_idx))
        self.batches_por_epoch = max(1, math.ceil(maior / self.k))
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.batches_por_epoch):
            pos_batch = rng.choice(self.pos_idx, size=self.k, replace=True)
            neg_batch = rng.choice(self.neg_idx, size=self.k, replace=True)
            lote = np.concatenate([pos_batch, neg_batch])
            rng.shuffle(lote)
            yield lote.tolist()

    def __len__(self) -> int:
        return self.batches_por_epoch


def create_dataloaders(
    manifest: pd.DataFrame,
    image_root: str | Path,
    image_size: int,
    batch_size: int,
    num_workers: int = 0,
    color_jitter: bool = True,
    recorte=None,
    balancear_batch: bool = False,
    seed: int = 0,
) -> dict[str, DataLoader]:
    tfm = build_transforms(image_size, color_jitter=color_jitter)
    loaders: dict[str, DataLoader] = {}
    for split in ["train", "val", "test", "external_test"]:
        frame = manifest[manifest["split"] == split].copy()
        if frame.empty:
            continue
        ds = CervixImageDataset(
            frame, image_root=image_root,
            transform=tfm["train" if split == "train" else "eval"],
            recorte=recorte)
        # Balanceamento de lote só faz sentido no TREINO -- val/test
        # precisam refletir a prevalência real do acervo, senão as
        # métricas medidas ali deixam de significar o que deveriam.
        if split == "train" and balancear_batch:
            sampler = BalancedBatchSampler(
                ds.manifest["target"].to_numpy(), batch_size, seed=seed)
            loaders[split] = DataLoader(
                ds, batch_sampler=sampler,
                num_workers=num_workers, pin_memory=torch.cuda.is_available(),
            )
        else:
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=(split == "train"),
                num_workers=num_workers, pin_memory=torch.cuda.is_available(),
            )
    return loaders
