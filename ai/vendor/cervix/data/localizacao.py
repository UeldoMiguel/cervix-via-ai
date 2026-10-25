"""Localização da lesão por quadrante do relógio — alvo multi-rótulo.

Mesma ideia de `swede.py`, outra pergunta: não "que tipo de achado", mas
"ONDE no colo". A planilha de metadados descreve a posição por analogia ao
mostrador de um relógio (1-12 horas), às vezes um ponto único ("07 o'clock"),
às vezes um arco ("04-08 o'clock", incluindo arcos que atravessam o topo do
relógio: "11-02" = 11, 12, 1, 2), às vezes "All around" (a lesão inteira).

GRANULARIDADE: 4 QUADRANTES. O modelo de 12 horas do relógio foi
descartado — medido, com 12 classes e só 196 casos (74 positivos), cada
classe tinha poucos exemplos e o modelo de localização perdia para o
baseline trivial "sempre 12h" (47,4% contra 68,4% de acerto). Com 4
quadrantes o acaso já acerta 25% (contra ~8% de 12 classes), e cada classe
tem ~3x mais exemplos de treino.

CONVENÇÃO DOS QUADRANTES — a mesma da anotação clínica de referência
(crosshair vertical/horizontal sobre a imagem, limites EXATAMENTE nas
12h/3h/6h/9h do mostrador, não centrados neles):

    Q1 (superior-esquerdo)  — de 09h a 12h (horas 09, 10, 11)
    Q2 (superior-direito)   — de 12h a 03h (horas 12, 01, 02)
    Q3 (inferior-direito)   — de 03h a 06h (horas 03, 04, 05)
    Q4 (inferior-esquerdo)  — de 06h a 09h (horas 06, 07, 08)

Cada hora-limite (09h/12h/03h/06h) pertence ao quadrante que ela INICIA no
sentido horário — 12h é o início de Q2, não o fim de Q1. Esta mesma
partição é usada em `cervix_xai/relogio.py` para o perfil geométrico do
Grad-CAM — as duas listas têm de concordar em ordem e limites, ou o vetor
do modelo de localização e o vetor do Grad-CAM estariam comparando
quadrantes diferentes com o mesmo nome.

Um quadrante "cobre" a lesão com a MESMA semântica de uma hora: 1 se
QUALQUER hora do quadrante estiver marcada, 0 caso contrário, NaN quando o
caso não tem posição de relógio válida nenhuma.

Duas colunas auxiliares completam o alvo:
    loc_multiplos_quadrantes  — lesão em ≥2 dos 4 quadrantes do colo
    loc_lesao_extensa         — lesão cobrindo ≥50% da superfície do colo

Três valores da planilha não são posição de relógio de verdade — "All
around" à parte, "Endocervical", "Inside canal" e "on polyp" descrevem a
lesão dentro do canal ou sobre um pólipo, não uma posição na superfície
visível — viram NaN nas colunas de posição (mascarados na perda), não um
achado de "lesão ausente".
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

#: 4 quadrantes, MESMA ordem e limites de `cervix_xai.relogio.HORAS` — ver a
#: correspondência hora->quadrante no docstring do módulo.
QUADRANTES_RELOGIO: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")
_HORAS_POR_QUADRANTE: dict[str, frozenset[int]] = {
    "Q1": frozenset({9, 10, 11}),
    "Q2": frozenset({12, 1, 2}),
    "Q3": frozenset({3, 4, 5}),
    "Q4": frozenset({6, 7, 8}),
}

CRITERIOS_AUXILIARES: tuple[str, ...] = (
    "multiplos_quadrantes", "lesao_extensa",
)

#: Única granularidade de treino. `POSICOES_LOCALIZACAO` é o "grupo
#: principal" que `cervix/training/localizacao.py` passa como
#: `criterios_softmax` — nome genérico de propósito, para não amarrar quem
#: lê a um filtro de string frágil.
CRITERIOS_LOCALIZACAO: tuple[str, ...] = QUADRANTES_RELOGIO + CRITERIOS_AUXILIARES
POSICOES_LOCALIZACAO: tuple[str, ...] = QUADRANTES_RELOGIO

_COLUNAS_POSICAO = (
    "Location of the lesion by clock position",
    "additional position 1", "additional position 2", "additional position 3",
)

#: Descrevem localização dentro do canal/sobre pólipo — não uma hora do
#: mostrador. Não contam como "ausente" nem como nenhuma hora específica.
_NAO_E_POSICAO_DE_RELOGIO = {"endocervical", "inside canal", "on polyp"}

_RE_INTERVALO = re.compile(r"(\d{1,2})\s*-\s*(\d{1,2})")
_RE_HORA = re.compile(r"\d{1,2}")


def slug(criterio: str) -> str:
    """'Q1' -> 'loc_Q1', 'multiplos_quadrantes' -> 'loc_multiplos_quadrantes'."""
    return "loc_" + criterio


def _horas_do_texto(valor: object) -> set[int] | None:
    """Devolve o conjunto de horas (1-12) mencionadas num valor da planilha.

    None quando o valor não descreve posição de relógio nenhuma (canal,
    pólipo) ou está vazio — o chamador decide como mascarar isso.
    """
    if valor is None or (isinstance(valor, float) and pd.isna(valor)):
        return None
    texto = str(valor).strip().lower()
    if not texto or texto == "nan":
        return None
    if "all around" in texto:
        return set(range(1, 13))
    if texto in _NAO_E_POSICAO_DE_RELOGIO:
        return None

    intervalo = _RE_INTERVALO.search(texto)
    if intervalo:
        a, b = int(intervalo.group(1)), int(intervalo.group(2))
        if a <= b:
            return set(range(a, b + 1))
        # Arco que atravessa o topo do mostrador: "11-02" -> 11,12,1,2.
        return set(range(a, 13)) | set(range(1, b + 1))

    # "06 & 08 o'clock" ou combinações soltas: qualquer número 1-12 no texto.
    horas = {int(h) for h in _RE_HORA.findall(texto) if 1 <= int(h) <= 12}
    return horas or None


def _horas_do_caso(linha: pd.Series) -> set[int] | None:
    """União das horas de TODAS as colunas de posição de uma linha.

    Várias colunas ("additional position 1/2/3") existem porque um caso pode
    ter posições disjuntas anotadas separadamente — a lesão em si pode não
    ser um arco contínuo.
    """
    encontradas: set[int] = set()
    algum_valor_valido = False
    for coluna in _COLUNAS_POSICAO:
        horas = _horas_do_texto(linha.get(coluna))
        if horas is not None:
            encontradas |= horas
            algum_valor_valido = True
    return encontradas if algum_valor_valido else None


def load_localizacao_labels(meta_xlsx: str | Path) -> pd.DataFrame:
    """`case_number` + 4 colunas de quadrante + 2 auxiliares, todas 0/1/NaN."""
    bruto = pd.read_excel(meta_xlsx, header=1)
    faltando = set(_COLUNAS_POSICAO) - set(bruto.columns)
    if faltando:
        raise ValueError(
            f"Colunas de localização ausentes em {meta_xlsx}: {sorted(faltando)}")

    saida = pd.DataFrame({"case_number": bruto["Case Number"]})

    horas_por_linha = bruto.apply(_horas_do_caso, axis=1)

    # Quadrante = UNIÃO das horas que ele cobre, mesma semântica "cobre?" de
    # um rótulo por hora individual.
    for quadrante, horas_do_quadrante in _HORAS_POR_QUADRANTE.items():
        coluna = slug(quadrante)
        saida[coluna] = pd.array(
            [pd.NA if horas is None
             else int(bool(horas & horas_do_quadrante))
             for horas in horas_por_linha],
            dtype="Int64")

    quadrantes = pd.to_numeric(bruto["No of quadrants"], errors="coerce")
    saida[slug("multiplos_quadrantes")] = (
        quadrantes.ge(2).astype("Int64").where(quadrantes.notna()))

    ordem_percentual = {"< 25%": 0, "25-50%": 1, "50-75%": 2, "> 75%": 3}
    percentual = bruto["% of cervix"].map(ordem_percentual)
    saida[slug("lesao_extensa")] = (
        percentual.ge(2).astype("Int64").where(percentual.notna()))

    return saida


def attach_localizacao_labels(manifest: pd.DataFrame,
                              meta_xlsx: str | Path) -> pd.DataFrame:
    """Junta os rótulos de localização (quadrante + auxiliares) ao
    manifesto, por `case_number`."""
    localizacao = load_localizacao_labels(meta_xlsx)
    return manifest.merge(localizacao, on="case_number", how="left")
