"""Construcao das arquiteturas e controle de congelamento do backbone.

TODAS as arquiteturas recebem a MESMA cabeça:

    Sequential(Dropout, Linear(in_f, 256), ReLU, Dropout, Linear(256, n_saidas))

Isso não é preferência estética — quatro partes do projeto dependem dessa
forma: o congelamento (`set_backbone_trainable`), o Grad-CAM
(`_gradcam_target_layer`), o vetor do espaço latente
(`cervix_xai.embeddings`, que engancha o ReLU do índice 2) e a leitura do
logit como `W·e + b` na análise de fronteira. Trocar a cabeça de uma
arquitetura sozinha quebraria as quatro em silêncio.

O que MUDA entre arquiteturas é só ONDE a cabeça mora e QUANTAS features
chegam nela — é o que a tabela `_ARQUITETURAS` registra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch.nn as nn
from torchvision import models


@dataclass(frozen=True)
class Arquitetura:
    """Como montar e onde operar numa arquitetura.

    `atributo_cabeca` é o caminho até o módulo que será substituído pela
    cabeça padrão. `indice` != None significa substituir só um elemento de um
    Sequential (ConvNeXt e MaxViT trazem pooling/normalização ANTES do
    classificador, e trocar o Sequential inteiro descartaria essas etapas).
    """

    construtor: Callable[..., nn.Module]
    pesos: object | None
    atributo_cabeca: str
    indice: int | None = None
    #: De onde ler `in_features`. None = do próprio módulo substituído.
    indice_features: int | None = None
    #: Alvo do Grad-CAM, resolvido por `_gradcam_target_layer`.
    alvo_cam: str = "features[-1]"
    #: Transformers emitem tokens (B,H,W,C) em vez de mapas (B,C,H,W); o
    #: pytorch-grad-cam precisa de um reshape_transform nesses casos.
    tokens: bool = False
    #: Resolução OBRIGATÓRIA, quando a arquitetura não aceita outra. MaxViT
    #: e CoAtNet particionam a imagem em janelas de tamanho fixo e falham em
    #: qualquer entrada que não seja 224 — inclusive 448. Medido, não suposto.
    tamanho_exigido: int | None = None


def _p(nome: str):
    """Enum de pesos do torchvision, quando existir na versão instalada."""
    return getattr(models, nome, None)


_ARQUITETURAS: dict[str, Arquitetura] = {
    # --- convolucionais clássicas ---
    "resnet34": Arquitetura(
        models.resnet34, _p("ResNet34_Weights"), "fc", alvo_cam="layer4[-1]"),
    "densenet121": Arquitetura(
        models.densenet121, _p("DenseNet121_Weights"), "classifier",
        alvo_cam="features[-1]"),

    # --- EfficientNet ---
    "efficientnet_b3": Arquitetura(
        models.efficientnet_b3, _p("EfficientNet_B3_Weights"), "classifier",
        indice_features=1),
    "efficientnet_b4": Arquitetura(
        models.efficientnet_b4, _p("EfficientNet_B4_Weights"), "classifier",
        indice_features=1),
    "efficientnet_v2_s": Arquitetura(
        models.efficientnet_v2_s, _p("EfficientNet_V2_S_Weights"), "classifier",
        indice_features=1),

    # --- móveis ---
    "mobilenet_v2": Arquitetura(
        models.mobilenet_v2, _p("MobileNet_V2_Weights"), "classifier",
        indice_features=1),
    "mobilenet_v3_large": Arquitetura(
        models.mobilenet_v3_large, _p("MobileNet_V3_Large_Weights"), "classifier",
        # in_features vem do PRIMEIRO Linear (960), não do último (1280): é ele
        # que recebe o mapa achatado quando a cabeça inteira é trocada.
        indice_features=0),

    # --- ConvNeXt (LayerNorm2d + Flatten precisam sobreviver) ---
    "convnext_tiny": Arquitetura(
        models.convnext_tiny, _p("ConvNeXt_Tiny_Weights"), "classifier",
        indice=2, alvo_cam="features[-1][-1]"),
    "convnext_small": Arquitetura(
        models.convnext_small, _p("ConvNeXt_Small_Weights"), "classifier",
        indice=2, alvo_cam="features[-1][-1]"),

    # --- transformers ---
    "swin_t": Arquitetura(
        models.swin_t, _p("Swin_T_Weights"), "head",
        alvo_cam="features[-1][-1].norm1", tokens=True),
    "maxvit_t": Arquitetura(
        models.maxvit_t, _p("MaxVit_T_Weights"), "classifier",
        # O classifier do MaxViT é [AdaptiveAvgPool2d, Flatten, LayerNorm,
        # Linear, Tanh, Linear]: substituir o Sequential inteiro removeria o
        # pooling, e a cabeça receberia um tensor 4-D. Trocamos só o último.
        indice=5, alvo_cam="blocks[-1]", tamanho_exigido=224),
}

#: Registradas só se `timm` estiver instalado — CoAtNet não existe no
#: torchvision. A ausência não impede o resto de funcionar. Todas exigem
#: 224x224, como as variantes "_rw_224" do nome já indicam.
_TIMM: dict[str, str] = {
    "coatnet_0": "coatnet_0_rw_224",
    "coatnet_1": "coatnet_rmlp_1_rw_224",
    "coatnet_nano": "coatnet_nano_rw_224",
}
_TAMANHO_TIMM = 224


class _ModeloTimm(nn.Module):
    """Backbone do timm (sem classificador) + a cabeça padrão do projeto.

    Criado com `num_classes=0`, o modelo do timm já devolve o vetor agrupado,
    então a cabeça se encaixa direto. Um módulo de verdade, e não uma troca
    do método `forward`, para que `state_dict`, `.to(device)` e o
    congelamento funcionem como em qualquer outra arquitetura.
    """

    def __init__(self, backbone: nn.Module, cabeca: nn.Sequential) -> None:
        super().__init__()
        self.backbone = backbone
        self.head_cervix = cabeca

    def forward(self, x):
        return self.head_cervix(self.backbone(x))


def arquiteturas_disponiveis() -> list[str]:
    """Nomes utilizáveis nesta instalação, na ordem em que são oferecidos."""
    nomes = [n for n, a in _ARQUITETURAS.items() if a.construtor is not None]
    import importlib.util
    if importlib.util.find_spec("timm") is not None:
        nomes += list(_TIMM)
    return nomes


def _construir_timm(architecture: str, pretrained: bool, cabeca) -> nn.Module:
    import timm
    backbone = timm.create_model(_TIMM[architecture], pretrained=pretrained,
                                 num_classes=0)  # devolve o vetor agrupado
    return _ModeloTimm(backbone, cabeca(backbone.num_features))


def build_model(
    architecture: str = "efficientnet_b3",
    pretrained: bool = True,
    dropout: float = 0.20,
    n_outputs: int = 1,
) -> nn.Module:
    """`n_outputs=1` é o classificador binário de sempre (1 logit + sigmoid).

    `n_outputs>1` dá uma saída por rótulo, cada uma com seu PRÓPRIO sigmoid
    independente (não softmax) — usado no treino multi-rótulo dos
    subcritérios de Swede (`cervix/training/multilabel.py`), onde um caso
    pode ter vasos atípicos E margem irregular ao mesmo tempo, não são
    classes mutuamente exclusivas. A exceção é o grupo softmax do treino de
    localização, montado em `cervix/models/losses.py`.
    """

    def _head(in_f: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_f, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, n_outputs),
        )

    if architecture in _TIMM:
        return _construir_timm(architecture, pretrained, _head)

    spec = _ARQUITETURAS.get(architecture)
    if spec is None or spec.construtor is None:
        raise ValueError(
            f"Arquitetura não suportada: {architecture}. "
            f"Disponíveis: {', '.join(arquiteturas_disponiveis())}")

    pesos = spec.pesos.DEFAULT if (pretrained and spec.pesos is not None) else None
    model = spec.construtor(weights=pesos)

    alvo = getattr(model, spec.atributo_cabeca)
    if spec.indice is not None:
        origem = alvo[spec.indice]
        alvo[spec.indice] = _head(origem.in_features)
    else:
        origem = alvo[spec.indice_features] if spec.indice_features is not None else alvo
        setattr(model, spec.atributo_cabeca, _head(origem.in_features))
    return model


def head_module(model: nn.Module, architecture: str) -> nn.Sequential:
    """A cabeça padrão instalada por `build_model` — fonte única de verdade.

    Congelamento, embeddings e leitura do logit precisam encontrar a MESMA
    cabeça; deixar cada um procurar por conta própria foi o que tornou
    frágil a versão anterior com quatro arquiteturas fixas.
    """
    if architecture in _TIMM:
        return model.head_cervix
    spec = _ARQUITETURAS.get(architecture)
    if spec is None:
        raise ValueError(f"Arquitetura não suportada: {architecture}")
    alvo = getattr(model, spec.atributo_cabeca)
    return alvo[spec.indice] if spec.indice is not None else alvo


def set_backbone_trainable(model: nn.Module, architecture: str, trainable: bool) -> None:
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_module(model, architecture).parameters():
        p.requires_grad = True


def _resolver(model: nn.Module, caminho: str) -> nn.Module:
    """Resolve 'features[-1][-1].norm1' a partir do modelo."""
    atual: object = model
    for parte in caminho.replace("]", "").split("."):
        if "[" in parte:
            nome, *indices = parte.split("[")
            if nome:
                atual = getattr(atual, nome)
            for i in indices:
                atual = atual[int(i)]
        else:
            atual = getattr(atual, parte)
    return atual  # type: ignore[return-value]


def tamanho_exigido(architecture: str) -> int | None:
    """Resolução obrigatória da arquitetura, ou None se aceitar qualquer uma.

    Existe porque MaxViT e CoAtNet particionam a entrada em janelas de
    tamanho fixo: em 384x384 eles não degradam, eles ESTOURAM. Deixar o
    treino descobrir isso na primeira iteração desperdiçaria o carregamento
    do modelo e do dataset.
    """
    if architecture in _TIMM:
        return _TAMANHO_TIMM
    spec = _ARQUITETURAS.get(architecture)
    return spec.tamanho_exigido if spec else None


def usa_tokens(architecture: str) -> bool:
    """Se a última camada emite tokens (B,H,W,C) em vez de mapa (B,C,H,W).

    Determina se o Grad-CAM precisa de `reshape_transform` — sem ele, o mapa
    de calor de um Swin sai com as dimensões trocadas e não significa nada.
    """
    spec = _ARQUITETURAS.get(architecture)
    return bool(spec and spec.tokens)


def _gradcam_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    if architecture in _TIMM:
        base = getattr(model, "backbone", model)
        blocos = getattr(base, "stages", None) or getattr(base, "blocks", None)
        if blocos is None:
            raise ValueError(f"GradCAM não suportado para {architecture}")
        return blocos[-1]
    spec = _ARQUITETURAS.get(architecture)
    if spec is None:
        raise ValueError(f"GradCAM não suportado para {architecture}")
    return _resolver(model, spec.alvo_cam)
