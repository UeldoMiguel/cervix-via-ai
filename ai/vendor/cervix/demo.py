"""Demonstracao rapida do fluxo completo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .data.prepare import prepare_iarc_dataset
from .training.train import train_model

def run_demo(zip_path: str | Path, data_dir: str | Path,
             output_dir: str | Path, seed: int) -> dict[str, Any]:
    print("=" * 72)
    print("DEMONSTRAÇÃO RÁPIDA — CERVIX VISUAL AI")
    print("=" * 72)
    prepare_iarc_dataset(zip_path, data_dir, seed)
    return train_model(
        manifest_path=Path(data_dir) / "manifest.csv",
        image_root=data_dir,
        output_dir=output_dir,
        architecture="efficientnet_b3",
        pretrained=True,
        image_size=384,
        batch_size=8,
        epochs=30,
        freeze_backbone_epochs=5,
        patience=15,
        bootstrap_iterations=500,
        device_name="auto",
        seed=seed,
    )
