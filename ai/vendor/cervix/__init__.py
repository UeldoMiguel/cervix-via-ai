"""
cervix — pipeline de visão computacional para inspeção visual do colo uterino.

Objetivo:
    Classificação binária de imagens pós-ácido acético (VIA) do IARC Cervical
    Image Bank:
        negative_or_low_grade  |  high_grade_or_cancer

Esta é a versão modular do script de arquivo único. Os corpos das funções foram
realocados VERBATIM do monolito, que segue preservado como artefato de
referência — é ele que produziu os resultados reportados, e a equivalência
numérica entre os dois é verificável com semente fixa.

Estrutura:
    config              caminhos padrão, mapas de rótulo, termos de alto grau
    utils               diretórios, semente, dispositivo, JSON
    xai_bridge          import guardado do pacote de explicabilidade
    data/
        prepare         extração do ZIP do IARC e montagem do manifesto
        dataset         CervixImageDataset e load_manifest
        transforms      augmentação de treino e transformação de avaliação
        loaders         DataLoaders por split, com amostragem balanceada
    models/
        build           arquiteturas e congelamento do backbone
        losses          Focal e BCE com label smoothing
    training/
        steps           mixup e uma época
        calibration     temperature scaling
        train           laço completo
    evaluation/
        metrics         métricas binárias, agregação por caso, bootstrap
        predict         inferência e avaliação por split
        plots           figuras
    terminal/
        display         imagens no terminal em ANSI 24-bit
        report          relatórios ASCII
    legacy_gradcam      Grad-CAM vanilla (fallback)
    inference           checkpoint, avaliação e predição avulsa
    cli                 linha de comando

Resultados experimentais. Não usar para decisão clínica.
"""

from __future__ import annotations

from .config import (
    DEFAULT_CHECKPOINT, DEFAULT_DATA_DIR, DEFAULT_IARC_ZIP, DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_DIR, HIGH_GRADE_TERMS, IMAGE_EXTENSIONS, IMAGE_TYPE,
    INDEX_TO_LABEL, LABEL_TO_INDEX, SCRIPT_DIR,
)

__all__ = [
    "SCRIPT_DIR", "DEFAULT_IARC_ZIP", "DEFAULT_DATA_DIR", "DEFAULT_MANIFEST",
    "DEFAULT_OUTPUT_DIR", "DEFAULT_CHECKPOINT", "IMAGE_EXTENSIONS", "IMAGE_TYPE",
    "LABEL_TO_INDEX", "INDEX_TO_LABEL", "HIGH_GRADE_TERMS",
]
