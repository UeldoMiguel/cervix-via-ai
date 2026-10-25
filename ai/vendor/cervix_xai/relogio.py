"""Mapa de calor -> perfil por quadrante, e concordância com um perfil
previsto por outro modelo.

Serve à validação cruzada localização<->XAI: o modelo de localização
(`cervix/training/localizacao.py`) prevê em QUE QUADRANTE do mostrador está
a lesão, treinado só com os rótulos da planilha; o Grad-CAM do
classificador binário mostra ONDE o classificador olhou, sem nunca ter
visto rótulo de posição nenhum. São dois caminhos independentes até a
mesma pergunta — se concordam, é evidência de que ambos apontam para
tecido de verdade; se divergem sistematicamente, um dos dois está errado e
vale inspeção.

GRANULARIDADE: 4 QUADRANTES — o modelo de 12 horas do relógio foi
descartado. Medido: com 12 classes e só 196 casos (74 positivos), cada
classe tinha poucos exemplos e o modelo de localização perdia para o
baseline trivial "sempre 12h" (47,4% contra 68,4% de acerto). Com 4
quadrantes o acaso já acerta 25% (contra ~8% de 12 setores), e cada classe
tem ~3x mais exemplos de treino.

CONVENÇÃO DOS QUADRANTES — a mesma da anotação clínica padrão (Swede/"No of
quadrants" da planilha IARC), com os limites EXATAMENTE nas 12h/3h/6h/9h do
mostrador, não centrados neles:

    Q1 (superior-esquerdo)  — de 09h a 12h (horas 09, 10, 11)
    Q2 (superior-direito)   — de 12h a 03h (horas 12, 01, 02)
    Q3 (inferior-direito)   — de 03h a 06h (horas 03, 04, 05)
    Q4 (inferior-esquerdo)  — de 06h a 09h (horas 06, 07, 08)

Cada hora-limite (09h/12h/03h/06h) pertence ao quadrante que ela INICIA no
sentido horário — 12h é o início de Q2, não o fim de Q1. Esta mesma
partição é usada em `cervix/data/localizacao.py` para agrupar os rótulos de
posição da planilha — as duas listas têm de concordar em ORDEM E LIMITES,
ou o vetor do modelo de localização e o vetor do Grad-CAM estariam
comparando quadrantes diferentes com o mesmo nome.

Convenção do mostrador (a mesma da planilha IARC): 12h para cima na imagem,
03h à direita, 06h para baixo, 09h à esquerda — a numeração Q1..Q4 segue o
sentido horário a partir do quadrante superior-esquerdo, como na anotação
manual de referência (crosshair vertical/horizontal sobre a imagem).

    ATENÇÃO — o centro do relógio aqui é o CENTROIDE DA ROI, não o orifício
    cervical externo (óstio). Clinicamente a posição se mede a partir do
    óstio; ele não está anotado no acervo, e estimá-lo por heurística de
    imagem seria uma segunda aproximação empilhada sobre a da ROI. Com o
    óstio perto do centro do campo — o caso usual nessas fotografias — as
    duas referências coincidem bem; num colo fotografado de through, não. É
    a limitação principal desta medida, e o motivo de ela valer como
    concordância relativa entre dois modelos, não como medida absoluta de
    posição anatômica.
"""

from __future__ import annotations

import numpy as np

from .utils import normalize01

#: Ordem canônica do perfil: índice 0 = Q1 (superior-esquerdo) ... índice 3
#: = Q4 (inferior-esquerdo), sentido horário. Igual à de
#: `cervix/data/localizacao.py::QUADRANTES_RELOGIO`, para os vetores dos
#: dois modelos serem comparáveis posição a posição sem tradução no meio.
HORAS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")

#: Quantos quadrantes — só existe para deixar `distancia_circular` e
#: `concordancia_aleatoria` explícitos sobre o N que usam, já que o modelo
#: de 12h foi descartado e não há mais um segundo valor de propósito real.
N_QUADRANTES = 4


def centro_do_relogio(roi_mask: np.ndarray) -> tuple[float, float]:
    """(linha, coluna) do centroide da ROI — a origem dos quadrantes.

    Centroide, e não centro da caixa delimitadora: a ROI do tecido costuma
    ser assimétrica (espéculo corta um lado), e a caixa seguiria o corte.
    """
    mask = np.asarray(roi_mask, dtype=bool)
    if not mask.any():
        h, w = mask.shape[:2]
        return (h - 1) / 2.0, (w - 1) / 2.0
    linhas, colunas = np.nonzero(mask)
    return float(linhas.mean()), float(colunas.mean())


def mapa_de_horas(shape: tuple[int, int],
                  centro: tuple[float, float]) -> np.ndarray:
    """Índice de quadrante (0=Q1 .. 3=Q4) de cada pixel.

    Os limites caem EXATAMENTE em 09h/12h/03h/06h (não centrados nessas
    horas) — por isso o deslocamento de 90° antes de dividir por quadrante:
    sem ele, o quadrante 0 sairia centrado em 12h (limites em 10h30/01h30),
    que é a convenção geométrica ingênua e NÃO a da anotação clínica de
    referência (crosshair sobre a imagem, Q1 começando às 09h).
    """
    altura, largura = shape
    linhas = np.arange(altura, dtype=np.float32)[:, None] - centro[0]
    colunas = np.arange(largura, dtype=np.float32)[None, :] - centro[1]

    # atan2(dx, -dy): 12h para cima (dy negativo) vira ângulo 0, e o ângulo
    # cresce no sentido horário — a convenção do mostrador, não a do círculo
    # trigonométrico (anti-horário a partir do leste).
    angulo = np.arctan2(colunas, -linhas) % (2.0 * np.pi)

    # Desloca a origem de 12h (ângulo 0) para 09h (ângulo -90°=270°, início
    # de Q1), depois trunca (não arredonda) em fatias de 90°: cada pixel cai
    # no quadrante que sua hora INICIA, não no mais próximo do centro.
    deslocado = (angulo + np.pi / 2.0) % (2.0 * np.pi)
    return (deslocado / (2.0 * np.pi) * 4.0).astype(np.int32) % 4


def perfil_horario(heatmap: np.ndarray,
                   roi_mask: np.ndarray,
                   centro: tuple[float, float] | None = None) -> np.ndarray:
    """Massa de atenção do mapa em cada quadrante, somando 1.

    Só conta o que cai DENTRO da ROI: atenção sobre espéculo ou parede
    vaginal não tem quadrante do colo para onde apontar, e incluí-la só
    contaminaria o perfil com o viés de enquadramento (é o mesmo motivo de
    `roi.roi_leakage` existir como métrica separada).

    Devolve um vetor de zeros quando não sobra atenção nenhuma na ROI — o
    chamador trata isso como "sem perfil", não como perfil uniforme.
    """
    mapa = normalize01(heatmap)
    roi = np.asarray(roi_mask, dtype=bool)
    if roi.shape != mapa.shape:
        raise ValueError(
            f"ROI {roi.shape} e mapa {mapa.shape} têm tamanhos diferentes")

    if centro is None:
        centro = centro_do_relogio(roi)
    quadrantes = mapa_de_horas(mapa.shape, centro)

    pesos = np.where(roi, mapa, 0.0).astype(np.float64)
    perfil = np.bincount(quadrantes.ravel(), weights=pesos.ravel(),
                         minlength=N_QUADRANTES)

    total = perfil.sum()
    return (perfil / total).astype(np.float32) if total > 0 else perfil.astype(np.float32)


def distancia_circular(quadrante_a: int, quadrante_b: int) -> int:
    """Distância entre dois quadrantes pelo caminho mais curto (0..2).

    Q4 e Q1 (índices 3 e 0) distam 1, não 3 — sem isto, um acerto quase
    perfeito que cruza o limite Q4/Q1 (09h) contaria como o pior erro
    possível.
    """
    bruta = abs(int(quadrante_a) - int(quadrante_b)) % N_QUADRANTES
    return int(min(bruta, N_QUADRANTES - bruta))


def concordancia(perfil_xai: np.ndarray,
                 perfil_modelo: np.ndarray) -> dict[str, float]:
    """Compara os dois perfis de 4 quadrantes.

    As métricas se cobrem mutuamente porque falham por motivos diferentes:

    `r_pearson` olha o formato inteiro da distribuição, mas dilui um acerto
    de pico num mar de quadrantes irrelevantes. `pico_igual`/`distancia_pico`
    olham só o máximo — o que a leitura clínica de fato usa ("a lesão está
    no quadrante superior-esquerdo") — mas ignoram tudo em volta. `cosseno`
    fica entre os dois: sensível ao formato, sem exigir médias iguais.

    NaN em `r_pearson` quando um dos perfis é constante (correlação
    indefinida), o que acontece de verdade quando o modelo de localização
    prevê a mesma probabilidade para os 4 quadrantes.
    """
    a = np.asarray(perfil_xai, dtype=np.float64).ravel()
    b = np.asarray(perfil_modelo, dtype=np.float64).ravel()
    if a.size != N_QUADRANTES or b.size != N_QUADRANTES:
        raise ValueError(
            f"Perfis devem ter {N_QUADRANTES} quadrantes, veio {a.size} e {b.size}")

    pico_a, pico_b = int(np.argmax(a)), int(np.argmax(b))
    resultado = {
        "pico_xai": HORAS[pico_a],
        "pico_modelo": HORAS[pico_b],
        "pico_igual": float(pico_a == pico_b),
        "distancia_pico": float(distancia_circular(pico_a, pico_b)),
        # Vizinhança de +-1 quadrante: a anotação da planilha é do olho de
        # um colposcopista, não de um transferidor, e o quadrante vizinho
        # está dentro da incerteza de quem anotou.
        "pico_proximo": float(distancia_circular(pico_a, pico_b) <= 1),
    }

    if a.std() > 0 and b.std() > 0:
        resultado["r_pearson"] = float(np.corrcoef(a, b)[0, 1])
        resultado["cosseno"] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    else:
        resultado["r_pearson"] = float("nan")
        resultado["cosseno"] = float("nan")
    return resultado


def concordancia_aleatoria(n_amostras: int = 20000,
                           seed: int = 0) -> dict[str, float]:
    """Linha de base: dois perfis SORTEADOS, mesma métrica.

    Sem isto não dá para ler `pico_igual`: com 4 quadrantes o acaso já
    acerta o pico 25% das vezes, e `pico_proximo` conta o pico e os 2
    vizinhos — 3 dos 4 quadrantes, 75%. Uma concordância só significa
    alguma coisa acima disto.
    """
    rng = np.random.default_rng(seed)
    picos_a = rng.integers(0, N_QUADRANTES, size=n_amostras)
    picos_b = rng.integers(0, N_QUADRANTES, size=n_amostras)
    bruta = np.abs(picos_a - picos_b) % N_QUADRANTES
    distancias = np.minimum(bruta, N_QUADRANTES - bruta)
    return {
        "pico_igual": float((distancias == 0).mean()),
        "pico_proximo": float((distancias <= 1).mean()),
        "distancia_pico": float(distancias.mean()),
    }
