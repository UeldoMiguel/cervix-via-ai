"""Treino de localização: 4 quadrantes do mostrador como distribuição + 2
auxiliares.

Wrapper fino sobre `_multilabel_core.treinar_multirrotulo` — mesma máquina do
treino multi-rótulo de Swede (`multilabel.py`), outro alvo: "ONDE no colo" em
vez de "que tipo de achado". Ver `cervix/data/localizacao.py` para como os
4 quadrantes e os 2 rótulos auxiliares (múltiplos quadrantes, lesão extensa)
são extraídos da planilha de metadados.

GRANULARIDADE: 4 QUADRANTES. O modelo de 12 horas do relógio foi
descartado — medido, com 12 classes e só 196 casos, o modelo perdia para o
baseline trivial "sempre 12h" (47,4% contra 68,4% de acerto): granularidade
fina demais para o tamanho do acervo. Com 4 classes o acaso já acerta 25%
(contra ~8% de 12), e cada classe tem ~3x mais exemplos.

Os 4 quadrantes formam um GRUPO SOFTMAX (concorrem entre si), e não
sigmoides independentes como na primeira versão (testada com 12 horas). O
motivo é empírico: com sigmoides independentes o treino colapsou — as
saídas viraram um fator único de gravidade (correlação média +0,95 entre
elas na versão de 12 horas, 96,7% da variância num só componente, pico
caindo em 12h em 65% das imagens), e a concordância com o Grad-CAM ficou no
nível do acaso. `MaskedSoftmaxCrossEntropy` documenta o mecanismo. Os 2
auxiliares seguem como sigmoides: são perguntas binárias que não competem
com quadrante nenhum.

Para reproduzir o comportamento de sigmoides independentes (comparação,
ablação), passe `horas_independentes=True`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_META_XLSX, DEFAULT_OUTPUT_DIR
from ..data.localizacao import (CRITERIOS_AUXILIARES, POSICOES_LOCALIZACAO,
                                attach_localizacao_labels, slug)
from ._multilabel_core import treinar_multirrotulo


def train_localizacao(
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
    horas_independentes: bool = False,
) -> dict[str, Any]:
    criterios = list(POSICOES_LOCALIZACAO) + list(CRITERIOS_AUXILIARES)
    colunas = [slug(c) for c in criterios]

    # O grupo que concorre no softmax vem de uma lista NOMEADA
    # (`POSICOES_LOCALIZACAO`), não de um filtro por sufixo de string — um
    # filtro como "termina em 'h'" quebraria em silêncio com nomes de
    # quadrante ('Q1'..'Q4'), que não terminam em "h": o grupo ficaria vazio
    # e o treino cairia de volta a sigmoides independentes sem avisar.
    return treinar_multirrotulo(
        criterios=criterios, colunas=colunas,
        criterios_softmax=None if horas_independentes else list(POSICOES_LOCALIZACAO),
        manifest_path=manifest_path, attach_labels_fn=attach_localizacao_labels,
        meta_xlsx=meta_xlsx, image_root=image_root, output_dir=output_dir,
        prefixo_arquivo="localizacao",
        rotulo_treino="Treino localização (quadrante)",
        rotulo_cobertura="Cobertura da localização por quadrante",
        architecture=architecture, pretrained=pretrained, image_size=image_size,
        batch_size=batch_size, epochs=epochs, freeze_backbone_epochs=freeze_backbone_epochs,
        patience=patience, learning_rate=learning_rate, weight_decay=weight_decay,
        dropout=dropout, color_jitter=color_jitter, device_name=device_name, seed=seed,
    )
