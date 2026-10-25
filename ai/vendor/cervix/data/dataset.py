"""Dataset de imagens e leitura do manifesto."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..config import LABEL_TO_INDEX

class CervixImageDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        image_root: str | Path,
        transform: Callable | None = None,
        recorte: Callable | None = None,
    ) -> None:
        self.manifest = manifest.reset_index(drop=True).copy()
        self.image_root = Path(image_root)
        self.transform = transform
        #: Recebe (imagem, caminho) e devolve a imagem recortada. Separado do
        #: `transform` porque precisa do CAMINHO para achar a máscara, e a
        #: cadeia do torchvision só passa a imagem. Roda ANTES do transform:
        #: recortar depois do resize desperdiçaria a resolução que o recorte
        #: existe para recuperar.
        self.recorte = recorte

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.manifest.iloc[idx]
        img_path = Path(row["image_path"])
        if not img_path.is_absolute():
            img_path = self.image_root / img_path
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.recorte is not None:
                img = self.recorte(img, img_path)
            if self.transform:
                img = self.transform(img)
        target = int(row["target"])
        if torch.isnan(img).any() or torch.isinf(img).any():
            raise RuntimeError(f"Tensor inválido na imagem: {img_path}")
        return img, torch.tensor(target, dtype=torch.float32), str(row["patient_id"])

class CervixPairedDataset(Dataset):
    """Duas vistas por exemplo: "antes" (soro fisiológico) e "depois" do
    ácido acético, do MESMO caso.

    Exige a coluna `before_image_path` (ver `data/pairing.py`). Quando ela é
    nula para uma linha — 52 dos 196 casos não têm as duas vistas baixadas no
    acervo — a vista "depois" é repetida como as duas entradas, em vez de
    excluir o caso: perder 27% dos exemplos rotulados custaria mais do que o
    degrau de qualidade de treinar com uma vista duplicada nesses casos.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        image_root: str | Path,
        transform: Callable | None = None,
        recorte: Callable | None = None,
    ) -> None:
        if "before_image_path" not in manifest.columns:
            raise ValueError(
                "Manifesto sem 'before_image_path' — rode "
                "`pairing.attach_before_images()` antes de montar este dataset.")
        self.manifest = manifest.reset_index(drop=True).copy()
        self.image_root = Path(image_root)
        self.transform = transform
        #: Aplicado independentemente em CADA vista (antes/depois têm
        #: máscaras de ROI próprias, achadas pelo nome do próprio arquivo —
        #: ver `RecorteROI`), antes do transform. Mesmo contrato de
        #: `CervixImageDataset.recorte`.
        self.recorte = recorte

    def __len__(self) -> int:
        return len(self.manifest)

    def _carregar(self, caminho: Path) -> torch.Tensor:
        with Image.open(caminho) as img:
            img = img.convert("RGB")
            if self.recorte is not None:
                img = self.recorte(img, caminho)
            if self.transform:
                img = self.transform(img)
        if torch.isnan(img).any() or torch.isinf(img).any():
            raise RuntimeError(f"Tensor inválido na imagem: {caminho}")
        return img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        row = self.manifest.iloc[idx]
        depois_path = Path(row["image_path"])
        if not depois_path.is_absolute():
            depois_path = self.image_root / depois_path

        antes_bruto = row.get("before_image_path")
        antes_path = (Path(antes_bruto) if isinstance(antes_bruto, str) and antes_bruto
                     else depois_path)

        antes = self._carregar(antes_path)
        depois = self._carregar(depois_path)
        target = int(row["target"])
        return antes, depois, torch.tensor(target, dtype=torch.float32), str(row["patient_id"])


class CervixMultiLabelDataset(Dataset):
    """Uma imagem, N rótulos independentes (subcritérios de Swede) + máscara.

    `colunas_rotulo` devem estar no manifesto como Int64 nullable (0/1/NA) —
    ver `cervix/data/swede.py::attach_swede_labels`. A máscara marca quais
    dos N rótulos foram REALMENTE observados nesta linha; o alvo em si vem
    zerado onde não foi observado (não importa o valor, a perda mascarada
    ignora essa posição via `mask=0`).
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        colunas_rotulo: list[str],
        image_root: str | Path,
        transform: Callable | None = None,
    ) -> None:
        faltando = set(colunas_rotulo) - set(manifest.columns)
        if faltando:
            raise ValueError(
                f"Colunas de rótulo ausentes no manifesto: {sorted(faltando)} — "
                "rode attach_swede_labels() antes de montar este dataset.")
        self.manifest = manifest.reset_index(drop=True).copy()
        self.colunas_rotulo = colunas_rotulo
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(
        self, idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        row = self.manifest.iloc[idx]
        img_path = Path(row["image_path"])
        if not img_path.is_absolute():
            img_path = self.image_root / img_path
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform:
                img = self.transform(img)
        if torch.isnan(img).any() or torch.isinf(img).any():
            raise RuntimeError(f"Tensor inválido na imagem: {img_path}")

        valores = row[self.colunas_rotulo]
        mask = torch.tensor(
            [0.0 if pd.isna(v) else 1.0 for v in valores], dtype=torch.float32)
        alvo = torch.tensor(
            [0.0 if pd.isna(v) else float(v) for v in valores], dtype=torch.float32)
        return img, alvo, mask, str(row["patient_id"])


def load_manifest(path: str | Path) -> pd.DataFrame:
    manifest = pd.read_csv(path)
    required = {"image_path", "patient_id", "label", "split"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Colunas ausentes: {sorted(missing)}")
    if "target" not in manifest.columns:
        manifest["target"] = manifest["label"].map(LABEL_TO_INDEX)
    if manifest["target"].isna().any():
        raise ValueError("Manifesto contém rótulos desconhecidos.")
    leaking = manifest.groupby("patient_id")["split"].nunique()
    leaking = leaking[leaking > 1]
    if not leaking.empty:
        raise ValueError(f"Vazamento de pacientes: {list(leaking.index[:10])}")
    return manifest
