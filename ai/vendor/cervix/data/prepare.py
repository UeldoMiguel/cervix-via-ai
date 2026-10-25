"""Extracao e organizacao do IARC Cervical Image Bank."""

from __future__ import annotations

import re
import zipfile
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import (
    DEFAULT_DATA_DIR, DEFAULT_IARC_ZIP, HIGH_GRADE_TERMS, IMAGE_EXTENSIONS,
    IMAGE_TYPE, INDEX_TO_LABEL,
)
from ..utils import ensure_dir

def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()

def derive_target(diagnosis: Any) -> int:
    return int(any(t in normalize_text(diagnosis) for t in HIGH_GRADE_TERMS))

def read_excel_from_zip(archive: zipfile.ZipFile, member: str, header: int) -> pd.DataFrame:
    return pd.read_excel(BytesIO(archive.read(member)), header=header)

def index_zip_images(archive: zipfile.ZipFile) -> dict[str, str]:
    index: dict[str, str] = {}
    for member in archive.namelist():
        if PurePosixPath(member).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        fname = PurePosixPath(member).name.lower()
        if fname in index:
            raise ValueError(f"Nome duplicado no ZIP: {fname}")
        index[fname] = member
    return index

def assign_case_splits(
    metadata: pd.DataFrame,
    seed: int = 42,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> pd.Series:
    train_ids, remaining_ids = train_test_split(
        metadata["patient_id"],
        train_size=train_fraction,
        random_state=seed,
        stratify=metadata["target"],
    )
    remaining = metadata[metadata["patient_id"].isin(remaining_ids)]
    relative_val = val_fraction / (1.0 - train_fraction)
    val_ids, test_ids = train_test_split(
        remaining["patient_id"],
        train_size=relative_val,
        random_state=seed,
        stratify=remaining["target"],
    )
    mapping = {pid: "train" for pid in train_ids}
    mapping.update({pid: "val" for pid in val_ids})
    mapping.update({pid: "test" for pid in test_ids})
    return metadata["patient_id"].map(mapping)

def prepare_iarc_dataset(
    zip_path: str | Path = DEFAULT_IARC_ZIP,
    output_dir: str | Path = DEFAULT_DATA_DIR,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    zip_path = Path(zip_path).resolve()
    output_dir = ensure_dir(output_dir).resolve()
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP não encontrado: {zip_path}")

    print(f"Lendo ZIP: {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        images_table = read_excel_from_zip(archive, "Cases - Images.xlsx", header=0)
        metadata = read_excel_from_zip(archive, "Cases Meta data.xlsx", header=1)
        zip_images = index_zip_images(archive)

        metadata = metadata.rename(columns={"\nProvisional diagnosis": "Provisional diagnosis"})
        metadata["Case Number"] = pd.to_numeric(metadata["Case Number"], errors="coerce")
        metadata = metadata.dropna(subset=["Case Number"]).copy()
        metadata["Case Number"] = metadata["Case Number"].astype(int)
        metadata["patient_id"] = metadata["Case Number"].map(lambda v: f"iarc_case_{v:03d}")
        metadata["target"] = metadata["Provisional diagnosis"].map(derive_target)
        metadata["label"] = metadata["target"].map(INDEX_TO_LABEL)

        images_table["Case Number"] = pd.to_numeric(images_table["Case Number"], errors="coerce")
        images_table = images_table.dropna(subset=["Case Number", "File"]).copy()
        images_table["Case Number"] = images_table["Case Number"].astype(int)
        selected = images_table[images_table["Type"] == IMAGE_TYPE].copy()

        selected_cases = set(selected["Case Number"].astype(int))
        metadata = metadata[metadata["Case Number"].isin(selected_cases)].copy()
        metadata["split"] = assign_case_splits(metadata, seed=seed)

        records: list[dict[str, Any]] = []
        for row in selected.to_dict(orient="records"):
            fname = str(row["File"]).strip()
            member = zip_images.get(fname.lower())
            if member is None:
                raise FileNotFoundError(f"Imagem não encontrada: {fname}")
            case_num = int(row["Case Number"])
            rel = Path("images") / f"case_{case_num:03d}" / fname
            dest = output_dir / rel
            ensure_dir(dest.parent)
            if not dest.exists():
                with archive.open(member) as src, dest.open("wb") as tgt:
                    tgt.write(src.read())
            records.append({
                "image_path": rel.as_posix(),
                "file_name": fname,
                "case_number": case_num,
                "image_type": row["Type"],
                "image_sort": row.get("Sort"),
            })

    image_manifest = pd.DataFrame(records).merge(
        metadata[["Case Number", "patient_id", "label", "target", "split",
                   "HPV", "Adequacy", "Transformation zone", "SwedeFinal",
                   "Provisional diagnosis", "Histopathology"]],
        left_on="case_number", right_on="Case Number",
        how="left", validate="many_to_one",
    )
    image_manifest["dataset"] = "IARC_Cervical_Image_Bank_Colposcopy"
    image_manifest["source_role"] = "primary"
    image_manifest = image_manifest.drop(columns=["Case Number"])

    case_manifest = metadata[["Case Number", "patient_id", "label", "target", "split",
                               "HPV", "Adequacy", "Transformation zone", "SwedeFinal",
                               "Provisional diagnosis", "Management", "Histopathology"]].copy()
    case_manifest["dataset"] = "IARC_Cervical_Image_Bank_Colposcopy"

    image_manifest.to_csv(output_dir / "manifest.csv", index=False, encoding="utf-8")
    case_manifest.to_csv(output_dir / "case_manifest.csv", index=False, encoding="utf-8")

    print(f"Manifesto: {output_dir / 'manifest.csv'}")
    print(f"Imagens: {len(image_manifest)} | Casos: {case_manifest['patient_id'].nunique()}")
    print(case_manifest.groupby(["split", "label"])["patient_id"].nunique().to_string())
    return image_manifest, case_manifest
