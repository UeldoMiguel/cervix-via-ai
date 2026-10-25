"""Subcritérios do escore de Swede — alvo multi-rótulo por tipo de achado.

O manifesto rotulado só tem um rótulo binário (alto grau/câncer vs
negativo/baixo grau) — "é grave", não "o que se vê". A planilha de metadados
do IARC (`Cases Meta data.xlsx`) tem os 5 subcritérios do escore de Swede,
cada um descrevendo um achado colposcópico específico:

    Aceto uptake    — intensidade da reação acetobranca
    Margins         — nitidez/regularidade da borda da lesão
    Vessels         — padrão vascular (ausente, fino, atípico)
    Lesion size     — extensão da lesão
    Iodine uptake   — captação de iodo (teste de Schiller)

Cada um vira um rótulo BINÁRIO independente: presença de qualquer grau de
anormalidade (2ª/3ª categoria do escore oficial) contra a categoria "normal"
(1ª categoria). NÃO reproduz a pontuação ordinal 0/1/2 do Swede original —
é uma simplificação deliberada para o primeiro modelo multi-rótulo; uma
versão ordinal fica para depois, se a binária mostrar sinal útil.

Fonte: cabeçalho real na LINHA 2 do Excel (header=1 no pandas) — a linha 1
só tem rótulos de grupo mesclados ("Swede score", "Grade 1 (minor)", ...).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Nome da coluna no manifesto/tensor, na mesma ordem em todo o pipeline.
SWEDE_CRITERIOS: tuple[str, ...] = (
    "Aceto uptake", "Margins", "Vessels", "Lesion size", "Iodine uptake",
)

#: Categoria "normal" (0) de cada critério — as demais categorias viram 1.
#: Iodine é o único invertido: castanho (Brown) = iodo-positivo = normal;
#: qualquer amarelo = iodo-negativo = achado anormal.
_CATEGORIA_NORMAL: dict[str, str] = {
    "Aceto uptake": "Nil or transparent",
    "Margins": "Nil or diffuse",
    "Vessels": "Absent",
    "Lesion size": "< 5 mm",
    "Iodine uptake": "Brown",
}


def slug(criterio: str) -> str:
    """'Aceto uptake' -> 'swede_aceto_uptake' — nome de coluna estável."""
    return "swede_" + criterio.lower().replace(" ", "_")


def load_swede_labels(meta_xlsx: str | Path) -> pd.DataFrame:
    """`case_number` + uma coluna binária (0/1/NaN) por subcritério de Swede.

    NaN quando o valor original era vazio ou "Unknown" (Iodine uptake tem 44
    "Unknown" em 200 casos) — a linha continua, mas ESSE rótulo específico
    deve ser mascarado na perda, nunca forçado a 0 ou 1 sem ter sido
    observado. Ver `cervix/models/losses.py::MaskedBCEWithLogits`.
    """
    bruto = pd.read_excel(meta_xlsx, header=1)
    faltando = set(SWEDE_CRITERIOS) - set(bruto.columns)
    if faltando:
        raise ValueError(
            f"Colunas de Swede ausentes em {meta_xlsx}: {sorted(faltando)} — "
            "o cabeçalho do Excel pode ter mudado de linha.")

    saida = pd.DataFrame({"case_number": bruto["Case Number"]})
    for criterio in SWEDE_CRITERIOS:
        normal = _CATEGORIA_NORMAL[criterio]
        serie = bruto[criterio].astype("string").str.strip()
        rotulo = pd.Series(pd.NA, index=serie.index, dtype="Int64")
        conhecido = serie.notna() & (serie.str.lower() != "unknown")
        rotulo.loc[conhecido] = (serie.loc[conhecido] != normal).astype("Int64")
        saida[slug(criterio)] = rotulo
    return saida


def attach_swede_labels(manifest: pd.DataFrame,
                        meta_xlsx: str | Path) -> pd.DataFrame:
    """Junta os 5 rótulos de Swede ao manifesto, por `case_number`.

    LEFT JOIN: casos sem entrada na planilha de metadados (não deveria
    acontecer, mas não é motivo pra derrubar o pipeline) ficam com os 5
    rótulos em NaN, mascarados na perda como qualquer outro "Unknown".
    """
    swede = load_swede_labels(meta_xlsx)
    return manifest.merge(swede, on="case_number", how="left")
