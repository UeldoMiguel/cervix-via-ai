"""Pareamento antes/depois do ácido acético, por caso.

O manifesto de treino só tem a vista "After acetic acid" — é a única com
rótulo histopatológico direto. A vista "antes" (After normal saline, o passo
do protocolo que precede a aplicação do ácido) mora no acervo bruto, fora do
manifesto, indexada por `Cases - Images.xlsx` (a planilha de metadados do
ZIP original, que tem o `Type` de cada uma das 913 imagens — informação que
NÃO existe nos arquivos preparados por `prepare.py`, que descarta tudo que
não seja "After acetic acid").
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import BEFORE_ACID_TYPE, DEFAULT_ACERVO_DIR, DEFAULT_TYPES_XLSX, IMAGE_TYPE


def _pasta_do_caso(case_number: int) -> str:
    """'Case 001' — o padrão de nome usado nas pastas do acervo bruto."""
    return f"Case {int(case_number):03d}"


def load_before_after_pairs(
    types_xlsx: str | Path = DEFAULT_TYPES_XLSX,
    acervo_dir: str | Path = DEFAULT_ACERVO_DIR,
) -> pd.DataFrame:
    """Uma linha por CASO com o arquivo "antes" e o(s) "depois" disponíveis.

    Preferência por caso, quando há mais de uma imagem do mesmo tipo: o menor
    `Sort` — é a ordem de captura, então a primeira imagem daquele tipo.

    Devolve colunas: case_number, before_file, before_path, after_file,
    after_path. Casos sem as DUAS vistas presentes NO DISCO (o `.xlsx` lista
    913, mas só as 293 "after acetic acid" foram baixadas por `prepare.py` —
    as demais só existem se o acervo bruto tiver sido copiado à parte) saem
    de fora, e não geram linha aqui.
    """
    tabela = pd.read_excel(types_xlsx, header=0)
    tabela = tabela.rename(columns={"Case Number": "case_number", "File": "file",
                                    "Type": "type", "Sort": "sort"})
    tabela["case_number"] = pd.to_numeric(tabela["case_number"], errors="coerce")
    tabela = tabela.dropna(subset=["case_number"])
    tabela["case_number"] = tabela["case_number"].astype(int)

    acervo_dir = Path(acervo_dir)

    def _melhor(grupo: pd.DataFrame, tipo: str) -> str | None:
        candidatos = grupo[grupo["type"] == tipo].sort_values("sort")
        return str(candidatos.iloc[0]["file"]) if not candidatos.empty else None

    linhas = []
    for case_number, grupo in tabela.groupby("case_number"):
        antes = _melhor(grupo, BEFORE_ACID_TYPE)
        depois = _melhor(grupo, IMAGE_TYPE)
        if antes is None or depois is None:
            continue
        pasta = acervo_dir / _pasta_do_caso(case_number)
        caminho_antes = pasta / antes
        caminho_depois = pasta / depois
        if not (caminho_antes.is_file() and caminho_depois.is_file()):
            # Listado na planilha, mas o arquivo não está no acervo em disco
            # (acervo bruto não copiado, ou caso incompleto no download).
            continue
        linhas.append({
            "case_number": int(case_number), "before_file": antes,
            "before_path": str(caminho_antes), "after_file": depois,
            "after_path": str(caminho_depois),
        })

    return pd.DataFrame(linhas)


def attach_before_images(
    manifest: pd.DataFrame,
    types_xlsx: str | Path = DEFAULT_TYPES_XLSX,
    acervo_dir: str | Path = DEFAULT_ACERVO_DIR,
) -> pd.DataFrame:
    """Anexa `before_image_path` ao manifesto, casando por `case_number`.

    Linhas do manifesto sem par "antes" disponível saem com
    `before_image_path` nulo — quem consome decide se descarta ou trata como
    vista única (ver `CervixPairedDataset`, que aceita repetir a mesma imagem
    como as duas vistas quando falta o par, em vez de excluir o caso).
    """
    pares = load_before_after_pairs(types_xlsx, acervo_dir)
    if pares.empty:
        out = manifest.copy()
        out["before_image_path"] = None
        return out
    out = manifest.merge(
        pares[["case_number", "before_path"]].rename(
            columns={"before_path": "before_image_path"}),
        on="case_number", how="left")
    return out
