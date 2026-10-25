"""Modelo de duas vistas — mesmo backbone, aplicado a "antes" e "depois".

O backbone é COMPARTILHADO entre as duas vistas (mesmos pesos, duas
passadas), não duplicado: dobrar os parâmetros treináveis com só 144 pares
rotulados adicionaria capacidade justamente onde os dados são mais escassos.
As duas saídas de características são concatenadas antes da cabeça de
classificação, para o modelo aprender a DIFERENÇA entre as vistas — que é
onde mora o achado acetobranco — em vez de só ver duas fotos soltas.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

#: Arquiteturas com extrator de características documentado abaixo.
#: ConvNeXt tem um layout de `classifier` diferente o suficiente para
#: justificar suporte à parte; melhor recusar explicitamente do que montar
#: algo não verificado.
SUPPORTED_ARCHITECTURES = ("efficientnet_b3", "efficientnet_b4", "resnet34")


def _build_backbone(architecture: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Extrator de características (sem a cabeça) e a largura da saída."""
    if architecture == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        m = models.resnet34(weights=weights)
        extractor = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool,
                                  m.layer1, m.layer2, m.layer3, m.layer4)
        in_features = m.fc.in_features
    elif architecture in ("efficientnet_b3", "efficientnet_b4"):
        weights = ({"efficientnet_b3": models.EfficientNet_B3_Weights,
                   "efficientnet_b4": models.EfficientNet_B4_Weights}[architecture]
                  .DEFAULT if pretrained else None)
        ctor = {"efficientnet_b3": models.efficientnet_b3,
               "efficientnet_b4": models.efficientnet_b4}[architecture]
        m = ctor(weights=weights)
        extractor = m.features
        in_features = m.classifier[1].in_features
    else:
        raise ValueError(
            f"Multi-vista não suportado para '{architecture}'. "
            f"Use uma de: {SUPPORTED_ARCHITECTURES}.")
    return extractor, in_features


class TwoViewModel(nn.Module):
    def __init__(self, architecture: str, pretrained: bool = True, dropout: float = 0.20):
        super().__init__()
        if architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Multi-vista não suportado para '{architecture}'. "
                f"Use uma de: {SUPPORTED_ARCHITECTURES}.")
        self.architecture = architecture
        self.backbone, in_features = _build_backbone(architecture, pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, 1),
        )

    def _extrair(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return torch.flatten(self.pool(feats), 1)

    def forward(self, antes: torch.Tensor, depois: torch.Tensor) -> torch.Tensor:
        f_antes = self._extrair(antes)
        f_depois = self._extrair(depois)
        return self.head(torch.cat([f_antes, f_depois], dim=1)).squeeze(-1)


def build_two_view_model(
    architecture: str = "efficientnet_b3",
    pretrained: bool = True,
    dropout: float = 0.20,
) -> TwoViewModel:
    return TwoViewModel(architecture, pretrained=pretrained, dropout=dropout)


def set_backbone_trainable(model: TwoViewModel, trainable: bool) -> None:
    for p in model.parameters():
        p.requires_grad = trainable
    for p in model.head.parameters():
        p.requires_grad = True
