"""Box prompts setoriais gerados a partir dos rótulos que já existem.

Um prompt de caixa é o que MedSAM e SAM-HQ precisam para segmentar, e obtê-lo
costuma ser circular: para detectar a caixa você precisaria de um detector,
que precisaria das anotações que a segmentação vai gerar. Aqui a caixa sai de
rótulos já pagos — a posição em horas do relógio e o "% of cervix" da planilha
IARC — combinados com a geometria da ROI (`roi.estimate_cervix_roi`).

Nenhuma anotação nova, nenhuma dependência de SAM: este módulo é geometria
pura e pode ser validado visualmente antes de qualquer decisão sobre instalar
MedSAM ou SAM-HQ.

    O QUE ESTA CAIXA É E O QUE NÃO É. Ela delimita o setor do colo onde a
    planilha diz haver lesão — não a fronteira da lesão. Serve como PROMPT
    (a região onde o segmentador deve procurar), nunca como máscara nem como
    verdade de referência. A precisão dela é a da anotação clínica original,
    que é setorial e grosseira por natureza.

Convenção do mostrador idêntica à de `relogio.py`: 12h para cima, sentido
horário. As duas leituras precisam concordar, porque o mesmo centro de ROI
alimenta as duas.
"""

from __future__ import annotations

import numpy as np

from .relogio import centro_do_relogio, mapa_de_horas

#: Categorias de extensão da planilha -> fração de área representativa (o
#: ponto médio da faixa). "> 75%" vira 0,875 e não 1,0 porque lesão cobrindo
#: o colo inteiro é rara e a faixa é aberta.
EXTENSAO_PARA_FRACAO: dict[str, float] = {
    "< 25%": 0.125,
    "25-50%": 0.375,
    "50-75%": 0.625,
    "> 75%": 0.875,
}


def raio_equivalente(roi_mask: np.ndarray) -> float:
    """Raio do círculo de MESMA ÁREA da ROI.

    Mais estável que a distância máxima ao centroide, que um único pixel de
    borda ou um reflexo saliente inflaria.
    """
    area = float(np.asarray(roi_mask, dtype=bool).sum())
    return float(np.sqrt(area / np.pi)) if area > 0 else 0.0


def arcos_contiguos(horas: set[int]) -> list[list[int]]:
    """Agrupa horas em arcos contíguos, tratando a virada do mostrador.

    {11, 12, 1, 2} é UM arco (cruza o topo), não dois. {1, 2, 7, 8} são dois
    arcos separados — a lesão pode ter focos disjuntos, e cada foco merece
    sua própria caixa em vez de uma caixa gigante cobrindo o colo inteiro.
    """
    presentes = sorted(h for h in horas if 1 <= h <= 12)
    if not presentes:
        return []
    if len(presentes) == 12:
        return [presentes]

    # Começa numa hora cujo antecessor está ausente — assim o primeiro arco
    # não é cortado ao meio pela virada de 12 para 1.
    conjunto = set(presentes)
    inicio = next(h for h in presentes if ((h - 2) % 12) + 1 not in conjunto)

    arcos: list[list[int]] = []
    atual: list[int] = []
    h = inicio
    for _ in range(12):
        if h in conjunto:
            atual.append(h)
        elif atual:
            arcos.append(atual)
            atual = []
        h = (h % 12) + 1
    if atual:
        arcos.append(atual)
    return arcos


def raio_da_extensao(raio_roi: float, n_horas: int, fracao_area: float) -> float:
    """Até onde, radialmente, a lesão chega.

    Se a lesão ocupa a fração `f` da área do colo distribuída num arco de
    ângulo θ, a área do setor é (θ/2)·r², e a do colo é π·R². Igualando:

        r = R · sqrt(2πf / θ)

    Com θ = n·(2π/12), isso vira r = R·sqrt(12f/n). O caso "All around"
    (n=12) reduz a r = R·√f, que é o disco concêntrico de área f — a
    sanidade que se espera.

    Limitado a R: lesão fina e muito extensa produz r > R pela fórmula, o
    que só significa que ela não cabe naquele arco e transborda.
    """
    if n_horas <= 0 or raio_roi <= 0:
        return 0.0
    return float(min(raio_roi, raio_roi * np.sqrt(12.0 * fracao_area / n_horas)))


def mascara_setor(
    shape: tuple[int, int],
    centro: tuple[float, float],
    horas: list[int],
    raio_externo: float,
    raio_interno: float = 0.0,
) -> np.ndarray:
    """Máscara booleana do setor: as horas dadas, até o raio dado.

    Usa o MESMO `mapa_de_horas` do perfil do Grad-CAM — se as duas leituras
    divergissem de convenção, a comparação entre elas não significaria nada.
    """
    indices = mapa_de_horas(shape, centro)
    no_arco = np.isin(indices, [(h - 1) % 12 for h in horas])

    altura, largura = shape
    dy = np.arange(altura, dtype=np.float32)[:, None] - centro[0]
    dx = np.arange(largura, dtype=np.float32)[None, :] - centro[1]
    dist = np.sqrt(dy * dy + dx * dx)
    return no_arco & (dist <= raio_externo) & (dist >= raio_interno)


def _caixa_da_mascara(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) — formato que MedSAM e SAM-HQ esperam."""
    if not mask.any():
        return None
    linhas, colunas = np.nonzero(mask)
    return (int(colunas.min()), int(linhas.min()),
            int(colunas.max()) + 1, int(linhas.max()) + 1)


def boxes_setoriais(
    roi_mask: np.ndarray,
    horas: set[int],
    extensao: str | float | None = None,
    margem: float = 0.05,
) -> list[dict]:
    """Uma caixa por arco contíguo de lesão anotada.

    `extensao` aceita a string da planilha ("25-50%"), uma fração já
    numérica, ou None — neste caso assume-se que a lesão preenche o arco
    inteiro até a borda da ROI, que é o prompt mais permissivo.

    `margem` alarga a caixa em fração do raio da ROI. Existe porque a caixa
    justa é a do SETOR ANOTADO, e a lesão real quase nunca coincide com a
    fronteira administrativa de "07h a 09h" — apertar demais o prompt corta
    a borda que se quer justamente segmentar. MedSAM em particular é
    sensível a isto.
    """
    roi = np.asarray(roi_mask, dtype=bool)
    centro = centro_do_relogio(roi)
    raio = raio_equivalente(roi)
    if raio <= 0:
        return []

    if isinstance(extensao, str):
        fracao = EXTENSAO_PARA_FRACAO.get(extensao.strip())
    elif extensao is None:
        fracao = None
    else:
        fracao = float(extensao)

    arcos = arcos_contiguos(horas)
    n_total = sum(len(a) for a in arcos)
    raio_lesao = (raio if fracao is None
                  else raio_da_extensao(raio, n_total, fracao))

    folga = margem * raio
    saida: list[dict] = []
    for arco in arcos:
        setor = mascara_setor(roi.shape, centro, arco, raio_lesao)
        # O prompt não deve sair do tecido: fora da ROI está espéculo e
        # parede vaginal, e uma caixa que os inclui convida o segmentador a
        # pegar a borda metálica, que é o contorno mais forte da imagem.
        setor &= roi
        caixa = _caixa_da_mascara(setor)
        if caixa is None:
            continue
        x0, y0, x1, y1 = caixa
        altura, largura = roi.shape
        saida.append({
            "horas": arco,
            "box": (max(0, int(x0 - folga)), max(0, int(y0 - folga)),
                    min(largura, int(x1 + folga)), min(altura, int(y1 + folga))),
            "box_justa": caixa,
            "area_setor_px": int(setor.sum()),
            "raio_lesao": float(raio_lesao),
            "raio_roi": float(raio),
        })
    return saida
