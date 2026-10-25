"""Funcoes de perda para o desbalanceamento da base."""

from __future__ import annotations

import torch
import torch.nn as nn

class LabelSmoothingBCE(nn.Module):
    def __init__(self, smoothing: float = 0.05, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.smoothing = smoothing
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight
        )

class MaskedBCEWithLogits(nn.Module):
    """BCE por rótulo, ignorando entradas não observadas.

    Multi-rótulo: cada critério de Swede tem seu próprio sigmoid, e nem todo
    caso tem os 5 observados (Iodine uptake tem 44 "Unknown" em 200). Média
    só sobre as entradas com `mask=1`, por rótulo E por lote — um rótulo raro
    não pode ficar sem gradiente só porque outro rótulo do mesmo lote está
    mais completo.
    """

    def __init__(self, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none")
        bce = bce * mask
        # Por rotulo: soma dividida pelo numero de observados NAQUELE rotulo,
        # nao pelo total do tensor (senao um rotulo escasso pesa menos so por
        # ter mais mascara zero, nao por ser menos importante).
        por_rotulo = bce.sum(dim=0) / mask.sum(dim=0).clamp(min=1.0)
        return por_rotulo.mean()


class MaskedSoftmaxCrossEntropy(nn.Module):
    """Entropia cruzada com ALVO SUAVE sobre um grupo de saídas concorrentes.

    Existe para consertar um colapso medido de verdade. Com um sigmoid
    independente por hora do relógio, o treino de localização degenerou: as
    12 saídas passaram a subir e descer juntas (correlação média +0,95 entre
    elas, 1º componente principal explicando 96,7% da variância, e esse
    componente correlacionando 0,70 com a probabilidade do modelo binário).
    O modelo aprendeu GRAVIDADE replicada 12 vezes, não localização.

    O motor do colapso está nos rótulos: 44 dos 139 casos com posição
    anotada (32%) são "All around" — as 12 horas positivas ao mesmo tempo.
    Sob BCE independente, esses casos empurram todas as saídas para cima
    juntas, que é exatamente a direção do colapso. Sob softmax o mesmo caso
    vira alvo UNIFORME (1/12 em cada hora): deixa de ensinar "tudo alto" e
    passa a ensinar "sem preferência", que é o que o dado de fato diz.

    O alvo é normalizado para somar 1 — uma lesão que cobre 4 horas vira
    0,25 em cada uma. A perda é a entropia cruzada entre esse alvo e a
    distribuição prevista, o que força o modelo a DISTRIBUIR massa entre as
    horas em vez de elevar todas: sob softmax, subir uma hora obriga a
    descer outra.

    Linhas sem posição observada (`mask` zerada no grupo) saem da conta
    inteiras — não viram "lesão em lugar nenhum".
    """

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        # Uma linha só entra se o grupo inteiro foi observado: uma posição de
        # relógio parcialmente anotada não define distribuição nenhuma.
        observado = mask.min(dim=1).values > 0.5
        if not bool(observado.any()):
            return logits.sum() * 0.0  # mantém o grafo, gradiente nulo

        alvo = targets[observado]
        soma = alvo.sum(dim=1, keepdim=True)
        # Caso sem hora ativa nenhuma não define distribuição; é descartado
        # aqui em vez de virar um alvo uniforme falso.
        valido = (soma.squeeze(1) > 0)
        if not bool(valido.any()):
            return logits.sum() * 0.0

        alvo = (alvo[valido] / soma[valido])
        log_p = nn.functional.log_softmax(logits[observado][valido], dim=1)
        return -(alvo * log_p).sum(dim=1).mean()


class PerdaGrupoSoftmaxMaisSigmoides(nn.Module):
    """Combina um grupo softmax (saídas concorrentes) com sigmoides soltos.

    A localização precisa das duas coisas ao mesmo tempo: as 12 horas
    competem entre si (a lesão está mais numa que noutra), mas
    `multiplos_quadrantes` e `lesao_extensa` são perguntas binárias
    independentes, que não competem com hora nenhuma — mantê-las no mesmo
    softmax seria dizer que "lesão extensa" e "07h" são alternativas
    excludentes, o que não são.

    `peso_softmax` equilibra os dois termos. O padrão 1.0 os trata como
    igualmente importantes; a escala natural das duas perdas é parecida
    (ambas em nats por amostra), então não há normalização escondida aqui.
    """

    def __init__(self, indices_softmax: list[int], indices_sigmoide: list[int],
                 peso_softmax: float = 1.0):
        super().__init__()
        self.indices_softmax = list(indices_softmax)
        self.indices_sigmoide = list(indices_sigmoide)
        self.peso_softmax = float(peso_softmax)
        self.softmax = MaskedSoftmaxCrossEntropy()
        self.bce = MaskedBCEWithLogits()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        perda = self.peso_softmax * self.softmax(
            logits[:, self.indices_softmax], targets[:, self.indices_softmax],
            mask[:, self.indices_softmax])
        if self.indices_sigmoide:
            perda = perda + self.bce(
                logits[:, self.indices_sigmoide], targets[:, self.indices_sigmoide],
                mask[:, self.indices_sigmoide])
        return perda


class TverskyLoss(nn.Module):
    """Índice de Tversky como perda — pesa falso negativo e falso positivo
    SEPARADAMENTE, ao contrário do BCE (que trata os dois como o mesmo erro)
    e do `pos_weight` (que reescala a classe inteira, não o TIPO de erro).

        TI = TP / (TP + alpha·FP + beta·FN)
        perda = 1 - TI

    TP/FP/FN somados de forma SUAVE (probabilidades, não 0/1), para manter
    gradiente. `alpha + beta = 1` por convenção (Salehi et al., 2017) — com
    isso, `beta = 2·alpha` significa exatamente "custa duas vezes mais caro
    deixar passar um positivo do que soltar um falso alarme", sem mudar a
    escala geral da perda.

    NÃO recebe `pos_weight`: o alpha/beta já É o mecanismo de balanceamento
    desta perda. Aceitar os dois ajustaria o mesmo desequilíbrio duas vezes
    — o mesmo erro que já vimos com `pos_weight_multiplier` e o limiar
    (`cervix/training/train.py`), agora numa terceira variável. Quem usa
    Tversky deixa `pos_weight_multiplier=1,0`.

    ATENÇÃO — RESULTADO NEGATIVO MEDIDO NESTE ACERVO (~137 casos de treino):
    3 combinações testadas, todas com discriminação ruim (AUC de teste
    chegou a 0,344, PIOR que aleatório):

      1. beta=2/3, B4@384, micro-lote=4 (mixup=0,4): colapso total —
         sensibilidade 1,00 e especificidade ~0 desde a 1ª época, AUC de
         treino E validação sem sair do acaso por 7 épocas.
      2. beta=0,6, B4@384, micro-lote=4 (mixup=0,0): MESMO padrão,
         praticamente idêntico ao teste 1 — mudar o beta não teve efeito
         nenhum, o que descarta a calibração de beta como causa.
      3. beta=0,6, B3@384, micro-lote=8 (mixup=0,4): colapso MENOS
         extremo (Sens/Spec variam entre épocas, ex. época 4 chegou a
         Sens=0,82/Spec=0,44) — consistente com a causa abaixo —, mas o
         critério de seleção (pesado em sensibilidade) ainda escolheu uma
         época quase-toda-positiva (ép.2, Sens=1,00/Spec=0,06) em vez da
         mais equilibrada da mesma corrida, e o resultado no teste foi o
         pior dos três (AUC=0,344, Spec=0,000 — 0 de 19 negativos certos).

    CAUSA PROVÁVEL: esta perda é uma RAZÃO AGREGADA do lote inteiro
    (TP/FP/FN somados antes de dividir), diferente do BCE/Focal (média de
    termos por exemplo). Nesta GPU de 6 GB, B4@384 só cabe com micro-lote
    de 4 (acumulação de gradiente) — com ~38% de prevalência, vários
    micro-lotes de 4 não têm NENHUM positivo, e a perda vira quase
    constante nesses passos, dando um gradiente de altíssima variância que
    ignora a qualidade da predição. B3 (micro-lote=8) melhora um pouco,
    mas não o suficiente. CONCLUSÃO: Tversky não é recomendada para este
    acervo dado o hardware disponível — use `FocalLoss`
    (`pos_weight`), que já mede ~0,80 de AUC neste mesmo dataset e não
    sofre deste problema (é uma média por exemplo, não uma razão de lote).
    """

    def __init__(self, beta: float = 0.6, smooth: float = 1e-6):
        super().__init__()
        if not 0.0 < beta < 1.0:
            raise ValueError(f"beta deve estar em (0,1); veio {beta}")
        self.alpha = 1.0 - beta
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        tp = (p * targets).sum()
        fp = (p * (1.0 - targets)).sum()
        fn = ((1.0 - p) * targets).sum()
        indice_tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1.0 - indice_tversky


class FocalTverskyLoss(TverskyLoss):
    """Tversky elevada a `1/gamma`: `perda = (1 - TI)^(1/gamma)`.

    O expoente ("focal") é um mecanismo DIFERENTE do alpha/beta herdado de
    `TverskyLoss`: alpha/beta decide QUANTO custa cada TIPO de erro (falso
    negativo vs falso positivo); gamma decide QUANTO peso dar a exemplos
    DIFÍCEIS (TI baixo, perto de 0 → próximo de errar tudo) contra
    exemplos FÁCEIS (TI alto, perto de 1 → já quase acertando). Com
    `gamma > 1`, `1/gamma < 1`, e elevar um número em (0,1) a um expoente
    menor que 1 AUMENTA o valor — ou seja, achata a perda quando TI já
    está alto (fácil) e a mantém relativamente maior quando TI está baixo
    (difícil), concentrando o gradiente nos casos difíceis. Com
    `gamma = 1` isto é exatamente `TverskyLoss` (sem efeito focal).

    Pensada originalmente para desequilíbrio de classe EXTREMO (Abraham &
    Khan, 2019) — não é o caso deste acervo (~38% de prevalência). Aqui, o
    alpha/beta já é o mecanismo de sensibilidade; gamma soma uma SEGUNDA
    variável para calibrar contra a mesma validação pequena (29 casos) que
    já mostrou instabilidade neste projeto — ver docstring de
    `TverskyLoss` para o histórico de resultados negativos medidos com a
    Tversky simples neste acervo, que valem também aqui.
    """

    def __init__(self, beta: float = 0.6, gamma: float = 1.5, smooth: float = 1e-6):
        super().__init__(beta=beta, smooth=smooth)
        if gamma <= 0:
            raise ValueError(f"gamma deve ser positivo; veio {gamma}")
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        perda_tversky = super().forward(logits, targets)
        return perda_tversky.clamp(min=self.smooth) ** (1.0 / self.gamma)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        pt = torch.exp(-bce)
        return ((1 - pt) ** self.gamma * bce).mean()
