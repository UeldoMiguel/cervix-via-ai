"""Deep Feature Factorization — conceitos visuais não supervisionados.

NMF sobre as ativações da última camada convolucional decompõe a imagem em
poucos "conceitos" espaciais. Diferente do CAM, não responde "onde o modelo
olhou para decidir", e sim "que estruturas visuais distintas a rede codifica
nesta imagem". Útil para inspecionar se a rede separa epitélio acetobranco,
epitélio escamoso normal e espéculo como conceitos distintos.

É EXPLORATÓRIO e não supervisionado: a numeração dos conceitos não tem
significado clínico fixo e muda entre imagens. Não usar como evidência de
localização — para isso servem o CAM e a fusão acetobranca.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .cam import target_layers_for
from .torch_utils import base_module
from .utils import normalize01

try:
    from pytorch_grad_cam import DeepFeatureFactorization
    HAS_DFF = True
except ImportError:  # pragma: no cover
    HAS_DFF = False


def concept_maps(
    model: nn.Module,
    architecture: str,
    tensor: torch.Tensor,
    n_concepts: int = 4,
) -> list[np.ndarray]:
    """Devolve n_concepts mapas [0,1] no tamanho da entrada.

    Lista vazia se a biblioteca não suportar ou a fatoração falhar — é um
    recurso exploratório e nunca deve derrubar o pipeline.
    """
    if not HAS_DFF:
        return []

    base = base_module(model)
    base.eval()
    layer = target_layers_for(base, architecture, pyramid=False)[0]

    try:
        dff = DeepFeatureFactorization(model=base, target_layer=layer)
        # Precisa ser torch.Tensor: __call__ faz input_tensor.size(). Passar
        # numpy resolve .size como int e quebra com "'int' object is not
        # callable".
        result = dff(tensor, n_concepts)
    except Exception as exc:
        print(f"    Aviso: Deep Feature Factorization falhou "
              f"({type(exc).__name__}: {exc})")
        return []

    # Devolve (concepts, explanations[, concept_outputs]); explanations e uma
    # lista por item do lote, cada uma (K, H, W).
    explanations = None
    for item in (result if isinstance(result, (tuple, list)) else [result]):
        arr = np.asarray(item[0] if isinstance(item, list) and item else item)
        if arr.ndim == 3 and arr.shape[0] == n_concepts:
            explanations = arr
            break
        if arr.ndim == 4 and arr.shape[1] == n_concepts:
            explanations = arr[0]
            break
    if explanations is None:
        return []

    return [normalize01(explanations[k]) for k in range(explanations.shape[0])]
