"""Alvo de explicação para a cabeça binária de 1 logit."""

from __future__ import annotations

import torch


class BinaryLogitTarget:
    """Alvo para a cabeça de 1 logit deste pipeline.

    As classes-alvo padrão do pytorch-grad-cam assumem N logits com argmax e
    quebram com saída única. Além disso, explicar sempre o logit cru mostra só
    evidência PRÓ alto grau — num falso negativo é a evidência CONTRA que
    interessa.

        positive=True  -> por que o modelo diria "alto grau"
        positive=False -> por que o modelo diria "negativo/baixo grau"

    Dice(mapa classe+, mapa classe-) medido no EfficientNet-B3 treinado com
    imagens IARC reais: 0,19-0,21. Sobreposição parcial é esperada — as duas
    direções competem pelas mesmas estruturas anatômicas. Falha é Dice > 0,50.
    """

    def __init__(self, positive: bool = True) -> None:
        self.positive = bool(positive)
        self.sign = 1.0 if positive else -1.0

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        return self.sign * model_output.reshape(-1)[0]

    def __repr__(self) -> str:
        return f"BinaryLogitTarget(positive={self.positive})"
