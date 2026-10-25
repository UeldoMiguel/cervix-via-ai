"""Espaço latente: recuperação por exemplo (kNN) e projeção 2D (UMAP/t-SNE).

Complementa os mapas de saliência: em vez de "quais pixels sustentaram a
decisão", responde "que casos anteriores se parecem com este" (kNN) e "as
classes se separam no espaço que a rede aprendeu?" (UMAP/t-SNE). Reaproveita o
checkpoint já treinado — sem retreino, sem custo de GPU além de um forward por
imagem, ao contrário de ProtoPNet ou Concept Bottleneck Models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from .torch_utils import base_module

try:
    import umap
    HAS_UMAP = True
except ImportError:  # pragma: no cover
    HAS_UMAP = False


def _embedding_module(model: nn.Module, architecture: str) -> nn.Module:
    """Submódulo cuja saída é o vetor de 256 dimensões, pré-logit.

    A cabeça de classificação (`cervix.models.build.build_model`) é sempre
    `Sequential(Dropout, Linear(in_f,256), ReLU, Dropout, Linear(256,1))` nas
    quatro arquiteturas — só muda ONDE ela mora dentro do modelo. Hookar o
    ReLU (índice 2) pega a representação depois da não-linearidade, antes do
    dropout final e da camada de 1 saída — é o vetor mais discriminativo
    disponível sem abrir mão de ser de baixa dimensão.
    """
    if architecture == "resnet34":
        head = model.fc
    elif architecture.startswith("convnext"):
        head = model.classifier[2]
    elif architecture.startswith("maxvit"):
        # No MaxViT só o ÚLTIMO Linear foi trocado; o pooling e a normalização
        # originais continuam antes dele (ver cervix/models/build.py).
        head = model.classifier[5]
    elif architecture.startswith("swin"):
        head = model.head
    elif architecture.startswith("coatnet"):
        head = model.head_cervix
    elif (architecture.startswith(("efficientnet", "mobilenet"))
          or architecture.startswith("densenet")):
        head = model.classifier
    else:
        raise ValueError(f"Arquitetura não suportada para embeddings: {architecture}")
    return head[2]


def extract_embeddings(
    model: nn.Module,
    architecture: str,
    frame: pd.DataFrame,
    image_root: str | Path,
    image_size: int,
    device: torch.device,
    build_transforms_fn: Callable[[int], dict],
) -> dict[str, Any]:
    """Vetor de 256-D por imagem do `frame`, mais metadados alinhados por índice.

    Um forward por imagem — o mesmo hook que captura o embedding deixa a
    probabilidade sair do forward normal, sem passe extra.
    """
    base = base_module(model)
    base.eval()
    layer = _embedding_module(base, architecture)

    captured: list[torch.Tensor] = []
    handle = layer.register_forward_hook(lambda m, i, o: captured.append(o.detach()))

    transform = build_transforms_fn(image_size)["eval"]
    embeddings, probs, ids, patient_ids, targets, paths = [], [], [], [], [], []

    try:
        with torch.no_grad():
            for _, row in frame.iterrows():
                rel = row["image_path"]
                img_path = Path(image_root) / rel
                image = Image.open(img_path).convert("RGB")
                tensor = transform(image).unsqueeze(0).to(device)
                captured.clear()
                logit = base(tensor).reshape(-1)[0]
                prob = float(torch.sigmoid(logit).item())
                embeddings.append(captured[0][0].cpu().numpy())
                probs.append(prob)
                ids.append(str(rel))
                patient_ids.append(row.get("patient_id"))
                targets.append(int(row["target"]) if "target" in row.index
                               and pd.notna(row["target"]) else -1)
                paths.append(str(img_path))
    finally:
        handle.remove()

    return {
        "embeddings": np.stack(embeddings).astype(np.float32),
        "probabilities": np.asarray(probs, dtype=float),
        "image_ids": ids,
        "patient_ids": patient_ids,
        "targets": np.asarray(targets, dtype=int),
        "image_paths": paths,
    }


def embed_single_image(
    model: nn.Module,
    architecture: str,
    image_path: str | Path,
    image_size: int,
    device: torch.device,
    build_transforms_fn: Callable[[int], dict],
) -> tuple[np.ndarray, float]:
    """Embedding + probabilidade de UMA imagem avulsa (fora do manifesto)."""
    base = base_module(model)
    base.eval()
    layer = _embedding_module(base, architecture)
    captured: list[torch.Tensor] = []
    handle = layer.register_forward_hook(lambda m, i, o: captured.append(o.detach()))
    try:
        transform = build_transforms_fn(image_size)["eval"]
        image = Image.open(image_path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            logit = base(tensor).reshape(-1)[0]
            prob = float(torch.sigmoid(logit).item())
        return captured[0][0].cpu().numpy().astype(np.float32), prob
    finally:
        handle.remove()


def nearest_neighbors(
    query: np.ndarray,
    embeddings: np.ndarray,
    k: int = 5,
    exclude_patient_id: str | None = None,
    patient_ids: list | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Índices e similaridades de cosseno dos k vizinhos mais próximos.

    Exclui o próprio paciente da consulta, quando informado: recuperar outra
    imagem do MESMO caso seria trivial (mesma pele, mesma iluminação), não uma
    comparação clínica entre casos diferentes.
    """
    q = query / (np.linalg.norm(query) + 1e-8)
    e = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    sims = e @ q
    order = np.argsort(-sims)
    if exclude_patient_id is not None and patient_ids is not None:
        order = np.array([i for i in order if patient_ids[i] != exclude_patient_id
                          and sims[i] < 0.999999], dtype=int)
    else:
        order = order[sims[order] < 0.999999]
    return order[:k], sims[order[:k]]


def project_2d(
    embeddings: np.ndarray,
    seed: int = 42,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> tuple[np.ndarray, str]:
    """Projeção 2D do espaço latente. UMAP se disponível, senão t-SNE.

    O método usado importa para a legenda da figura: os dois têm garantias
    diferentes (UMAP tende a preservar mais estrutura global; t-SNE é o
    fallback quando `umap-learn` não está instalado).
    """
    n = embeddings.shape[0]
    if HAS_UMAP and n > n_neighbors:
        reducer = umap.UMAP(n_neighbors=min(n_neighbors, n - 1), min_dist=min_dist,
                            random_state=seed)
        return reducer.fit_transform(embeddings), "UMAP"
    from sklearn.manifold import TSNE
    perplexity = max(5, min(30, (n - 1) // 3))
    reducer = TSNE(n_components=2, random_state=seed, perplexity=perplexity, init="pca")
    return reducer.fit_transform(embeddings), "t-SNE"
