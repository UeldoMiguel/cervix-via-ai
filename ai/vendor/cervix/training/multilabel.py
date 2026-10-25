"""Treino multi-rótulo: um sigmoid independente por subcritério de Swede.

Wrapper fino sobre `_multilabel_core.treinar_multirrotulo` — a lógica de
treino/seleção de checkpoint é compartilhada com `localizacao.py` (outro
alvo multi-rótulo, "onde" em vez de "que tipo"). Ver `_multilabel_core.py`
para o funcionamento e a justificativa da seleção de checkpoint por critério.

Split único (train/val/test do próprio manifesto), sem mixup (misturar duas
máscaras de "rótulo observado" é ambíguo), sem temperature scaling por
rótulo ainda — mesma trajetória que o classificador binário seguiu: prova o
conceito num split simples primeiro, estende para validação cruzada aninhada
depois se o multi-rótulo mostrar sinal útil.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_META_XLSX, DEFAULT_OUTPUT_DIR
from ..data.swede import SWEDE_CRITERIOS, attach_swede_labels, slug
from ._multilabel_core import treinar_multirrotulo


def train_multilabel(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    meta_xlsx: str | Path = DEFAULT_META_XLSX,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    architecture: str = "efficientnet_b3",
    pretrained: bool = True,
    image_size: int = 384,
    batch_size: int = 8,
    epochs: int = 80,
    freeze_backbone_epochs: int = 5,
    patience: int = 15,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    dropout: float = 0.20,
    color_jitter: bool = True,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    criterios = list(SWEDE_CRITERIOS)
    colunas = [slug(c) for c in criterios]
    return treinar_multirrotulo(
        criterios=criterios, colunas=colunas,
        manifest_path=manifest_path, attach_labels_fn=attach_swede_labels,
        meta_xlsx=meta_xlsx, image_root=image_root, output_dir=output_dir,
        prefixo_arquivo="multilabel",
        rotulo_treino="Treino multi-rótulo (Swede)",
        rotulo_cobertura="Cobertura dos subcritérios de Swede",
        architecture=architecture, pretrained=pretrained, image_size=image_size,
        batch_size=batch_size, epochs=epochs, freeze_backbone_epochs=freeze_backbone_epochs,
        patience=patience, learning_rate=learning_rate, weight_decay=weight_decay,
        dropout=dropout, color_jitter=color_jitter, device_name=device_name, seed=seed,
    )
