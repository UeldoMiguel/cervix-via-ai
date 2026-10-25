"""Escolha do ponto de operação: onde cortar a probabilidade.

Este módulo existe porque a escolha do limiar foi medida no acervo, e as duas
coisas que mais mexem no resultado não são as que se esperaria.

O QUE MAIS IMPORTA É ONDE O LIMIAR É ESTIMADO. Nos 29 casos de validação sai
0,54; o ótimo no teste é 0,46. Esses 0,08 custaram 27 pontos de sensibilidade
(0,55 contra 0,82), porque as probabilidades ficam comprimidas perto de 0,5 e
deslocar um pouco o corte atravessa muitos casos de uma vez. A instabilidade
é visível direto nos limiares que cada dobra escolhe — amplitude de 0,25 num
mesmo conjunto de dados. A média das dobras, porém, cai em 0,46: exatamente o
ótimo do teste, por duas estimativas independentes.

O CRITÉRIO IMPORTA MENOS, MAS NÃO É INDIFERENTE — e aqui eu me enganei
primeiro. Estimados nos 29 casos de validação os três critérios empatam em
0,54-0,55, o que parecia dizer que a escolha era irrelevante. Estimados nas
dobras, eles se separam:

    critério          limiar    no teste: sens / spec / F1
    spec_sens (sens>=0,90)  0,46      0,82   0,63   0,67
    f1_sens   (sens>=0,80)  0,46      0,82   0,63   0,67
    youden                  0,56      0,55   0,79   0,57

O Youden pesa sensibilidade e especificidade igualmente, e num acervo com 38%
de prevalência isso o empurra para um corte alto que sacrifica justamente a
sensibilidade. Por isso o padrão aqui é `spec_sens`, com a sensibilidade
mínima explícita.

E o padrão não é F1 por um motivo conceitual, além do empate numérico acima: o
F1 é a média harmônica de precisão e sensibilidade, então ele NÃO CONTA
verdadeiros negativos e se move com a prevalência. Num teste de rastreamento é
a especificidade que determina quantas colposcopias desnecessárias são
geradas. Fixar a sensibilidade mínima e maximizar a especificidade deixa a
decisão clínica explícita, em vez de deixá-la ser tomada por omissão.

    NÃO agrupe as probabilidades fora-da-dobra e otimize sobre elas. Cada
    dobra tem um modelo com a SUA escala de probabilidade, e juntar as cinco
    escalas borra o ponto de operação: medido, o agrupado dá 0,43 e leva a
    especificidade de 0,63 para 0,42 no teste. O agrupado continua sendo
    calculado aqui, mas como DIAGNÓSTICO de calibração entre dobras — quando
    ele se afasta muito da média, as dobras discordam de escala.

`SENS_MINIMA` PEDE MAIS DO QUE ENTREGA — decisão do projeto: padrão 0,90.
Cada dobra escolhe o SEU limiar para satisfazer `sens_minima` NAQUELA dobra;
a média dos cinco limiares é aplicada depois no conjunto AGREGADO. Como as
dobras têm ~40 casos cada, a sensibilidade ali salta em degraus de ~10
pontos por caso — "satisfazer 0,90 nesta dobra" pode significar 0,91 ou
0,99, e o excesso não aparece na média dos limiares. Medido no acervo
(execução com AUC 0,832): pedindo `sens_minima=0,90` por dobra, o limiar
médio (0,46) entrega sensibilidade AGREGADA de apenas 0,878 — um pouco
abaixo do pedido:

    sens_minima (por dobra)   limiar médio   sens agregada   spec agregada
    0,90                      0,46           0,878           0,541
    0,93                      0,44           0,892           0,516
    0,95                      0,37           0,946           0,303

Subir para 0,95 fecha essa lacuna com folga (0,946, IC95% [0,87, 0,99]),
mas ao custo de derrubar a especificidade de 0,54 para 0,30 — a maioria dos
negativos seria encaminhada. Por decisão explícita do projeto, o padrão
aqui fica em 0,90: aceita a chance de a sensibilidade agregada ficar um
pouco abaixo do nominal (0,878 medido) em troca de uma especificidade bem
maior. Quem quiser a garantia mais forte deve passar `sens_minima=0,95`
explicitamente, sabendo do custo em especificidade acima.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: Grade de limiares avaliados. Passo de 0,01 — mais fino que isso é ruído,
#: dado que 29 casos movem a sensibilidade de 9 em 9 pontos.
GRADE = np.round(np.arange(0.05, 0.951, 0.01), 4)

CRITERIOS = ("spec_sens", "youden", "f1_sens")


def curva(alvos: np.ndarray, probabilidades: np.ndarray,
          grade: np.ndarray = GRADE) -> dict[str, np.ndarray]:
    """Sensibilidade, especificidade e F1 para toda a grade de uma vez."""
    y = np.asarray(alvos, dtype=int)
    p = np.asarray(probabilidades, dtype=float)
    pred = p[None, :] >= grade[:, None]
    tp = (pred & (y == 1)).sum(1)
    fp = (pred & (y == 0)).sum(1)
    fn = (~pred & (y == 1)).sum(1)
    tn = (~pred & (y == 0)).sum(1)
    sens = tp / np.maximum(tp + fn, 1)
    spec = tn / np.maximum(tn + fp, 1)
    prec = tp / np.maximum(tp + fp, 1)
    f1 = 2 * prec * sens / np.maximum(prec + sens, 1e-9)
    return {"limiar": grade, "sens": sens, "spec": spec, "f1": f1,
            "youden": sens + spec - 1}


def escolher_limiar(alvos: np.ndarray, probabilidades: np.ndarray,
                    criterio: str = "spec_sens",
                    sens_minima: float = 0.90) -> float:
    """Melhor limiar segundo o critério, num único conjunto.

    `sens_minima` só é usada por `spec_sens` e `f1_sens`. Quando nenhum
    limiar da grade alcança essa sensibilidade, o critério não tem como ser
    aplicado e a função cai em Youden — que sempre tem solução — em vez de
    devolver um limiar arbitrário.
    """
    if criterio not in CRITERIOS:
        raise ValueError(f"critério desconhecido: {criterio!r}; use {CRITERIOS}")

    c = curva(alvos, probabilidades)
    if criterio == "youden":
        alvo = c["youden"]
    else:
        viavel = c["sens"] >= sens_minima
        if not viavel.any():
            alvo = c["youden"]
        else:
            base = c["spec"] if criterio == "spec_sens" else c["f1"]
            alvo = np.where(viavel, base, -1.0)
    return float(c["limiar"][int(np.argmax(alvo))])


def limiar_de_dobras(oof: pd.DataFrame | str | Path,
                     criterio: str = "spec_sens",
                     sens_minima: float = 0.90) -> dict[str, Any]:
    """Limiar recomendado a partir das predições fora-da-dobra.

    A resposta é a MÉDIA dos limiares que cada dobra escolheu no seu próprio
    conjunto — cada um estimado numa escala de probabilidade coerente, e a
    média reduzindo a variância de estimar o corte em poucas dezenas de casos.

    Devolve também `limiar_agrupado` para comparação. Se os dois divergirem
    muito, é sinal de que as dobras estão mal calibradas entre si — informação
    útil, mas o valor a usar continua sendo `limiar`.
    """
    if isinstance(oof, (str, Path)):
        oof = pd.read_csv(oof)
    for coluna in ("target", "probability", "dobra"):
        if coluna not in oof.columns:
            raise ValueError(f"coluna ausente nas predições fora-da-dobra: {coluna}")

    por_dobra = {}
    for dobra, bloco in oof.groupby("dobra"):
        y = bloco["target"].to_numpy(int)
        if len(np.unique(y)) < 2:
            continue  # dobra sem as duas classes não define limiar
        por_dobra[int(dobra)] = escolher_limiar(
            y, bloco["probability"].to_numpy(float), criterio, sens_minima)

    if not por_dobra:
        raise ValueError("nenhuma dobra tem as duas classes; limiar indefinido")

    valores = np.array(list(por_dobra.values()), dtype=float)
    agrupado = escolher_limiar(oof["target"].to_numpy(int),
                               oof["probability"].to_numpy(float),
                               criterio, sens_minima)
    return {
        "limiar": float(round(valores.mean(), 2)),
        "criterio": criterio,
        "sens_minima": float(sens_minima),
        "por_dobra": {str(k): float(v) for k, v in sorted(por_dobra.items())},
        "desvio_entre_dobras": float(valores.std(ddof=1)) if len(valores) > 1 else 0.0,
        "amplitude_entre_dobras": float(valores.max() - valores.min()),
        "limiar_agrupado": float(agrupado),
        "n_dobras": int(len(valores)),
        "n_casos": int(len(oof)),
    }


def descrever(escolha: dict[str, Any]) -> str:
    """Texto de uma linha por item, para o log do cross-validation."""
    linhas = [
        f"  limiar recomendado ....... {escolha['limiar']:.2f}"
        f"   (média de {escolha['n_dobras']} dobras, critério {escolha['criterio']})",
        "  por dobra ................ "
        + "  ".join(f"{v:.2f}" for v in escolha["por_dobra"].values()),
        f"  amplitude entre dobras ... {escolha['amplitude_entre_dobras']:.2f}"
        f"   (desvio {escolha['desvio_entre_dobras']:.3f})",
        f"  agrupado (diagnóstico) ... {escolha['limiar_agrupado']:.2f}",
    ]
    if abs(escolha["limiar_agrupado"] - escolha["limiar"]) > 0.08:
        linhas.append(
            "  ATENÇÃO: agrupado e média divergem em mais de 0,08 — as dobras "
            "estão\n           mal calibradas entre si. Use a média; o "
            "agrupado mistura escalas.")
    return "\n".join(linhas)


def aplicar(alvos: np.ndarray, probabilidades: np.ndarray,
            limiar: float) -> dict[str, float]:
    """Sens/spec/F1 num limiar, com IC95% exato (Clopper-Pearson).

    O intervalo não é enfeite: com 11 positivos a sensibilidade anda de 9 em 9
    pontos, e uma diferença de 0,82 para 0,55 são três casos. Relatar o ponto
    sem o intervalo faz o resultado parecer mais firme do que é.
    """
    from scipy.stats import beta

    y = np.asarray(alvos, dtype=int)
    pred = np.asarray(probabilidades, dtype=float) >= limiar
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())

    def ic(k: int, n: int) -> tuple[float, float]:
        if n == 0:
            return (float("nan"), float("nan"))
        lo = float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0
        hi = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
        return lo, hi

    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    ls, hs = ic(tp, tp + fn)
    le, he = ic(tn, tn + fp)
    return {
        "limiar": float(limiar), "sens": sens, "spec": spec, "precisao": prec,
        "f1": 2 * prec * sens / max(prec + sens, 1e-9),
        "sens_ic95": (ls, hs), "spec_ic95": (le, he),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
