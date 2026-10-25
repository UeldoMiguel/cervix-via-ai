"""Carga de checkpoint, avaliacao e predicao de imagem unica."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image

from .config import (
    DEFAULT_CHECKPOINT, DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_OUTPUT_DIR,
    INDEX_TO_LABEL,
)
from .data.dataset import load_manifest
from .data.loaders import create_dataloaders
from .recorte import construir as construir_recorte
from .data.transforms import build_transforms
from .evaluation.predict import evaluate_splits
from .models.build import build_model
from .terminal.report import print_terminal_metrics
from .utils import _json_default, select_device, write_json

def load_checkpoint_model(
    checkpoint_path: str | Path,
    device_name: str = "auto",
) -> tuple[nn.Module, dict[str, Any], torch.device]:
    device = select_device(device_name)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(ckpt["architecture"], pretrained=False,
                        dropout=float(ckpt.get("dropout", 0.4)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt, device


def probabilidades_multirrotulo(logits: torch.Tensor, ckpt: dict[str, Any]) -> torch.Tensor:
    """Logits -> probabilidades de um modelo multi-rótulo, na normalização
    que o treino de fato usou.

    Sigmoid em tudo, EXCETO nos critérios listados em `criterios_softmax` do
    checkpoint, que foram treinados concorrendo entre si (as 12 horas do
    relógio da localização) e precisam ser normalizados em conjunto. Ler com
    sigmoid uma saída treinada com softmax devolve um número que não é o que
    a perda otimizou — foi por isso que o grupo ficou gravado no checkpoint.

    Checkpoints anteriores à mudança não têm a chave e caem no sigmoid puro,
    que é o que os treinou.

    Aceita logits (N, C) ou (C,), devolvendo no mesmo formato.
    """
    unidimensional = logits.dim() == 1
    x = logits.unsqueeze(0) if unidimensional else logits

    probs = torch.sigmoid(x)
    grupo = ckpt.get("criterios_softmax") or []
    if grupo:
        criterios = list(ckpt["criterios"])
        indices = [criterios.index(c) for c in grupo if c in criterios]
        if indices:
            probs[:, indices] = torch.softmax(x[:, indices], dim=1)

    return probs.squeeze(0) if unidimensional else probs


def evaluate_checkpoint(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = 8,
    bootstrap_iterations: int = 500,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    # BUG PRE-EXISTENTE no monolito (mesma linha): output_dir chegava do
    # argparse como str e o `output_dir / "..."` abaixo estourava TypeError,
    # deixando `evaluate --output-dir <caminho>` inutilizavel. Nao afeta numero
    # nenhum ja reportado — e um caminho de codigo distinto do treino.
    output_dir = Path(output_dir)
    model, ckpt, device = load_checkpoint_model(checkpoint_path, device_name)
    manifest = load_manifest(manifest_path)
    # O recorte tem de acompanhar o treino. Se o modelo foi treinado com a
    # imagem recortada e a avaliacao usar o quadro cheio, cada imagem chega
    # numa escala diferente da que ele viu — descasamento silencioso, que nao
    # levanta erro e so aparece como metrica pior. Por isso a decisao vem do
    # CHECKPOINT, nao de um argumento: quem avalia nao precisa lembrar.
    loaders = create_dataloaders(
        manifest, image_root, int(ckpt["image_size"]), batch_size,
        num_workers=2 if torch.cuda.is_available() else 0,
        recorte=construir_recorte(bool(ckpt.get("recortar_roi", False)),
                                  ckpt.get("roi_dir")),
    )
    results = evaluate_splits(
        model, loaders, device, float(ckpt.get("threshold", 0.50)),
        output_dir, manifest, bootstrap_iterations, seed,
        temperature=float(ckpt.get("temperature", 1.0)),
    )
    summary = {"checkpoint": str(checkpoint_path), "device": str(device), "results": results}
    write_json(output_dir / "checkpoint_evaluation_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default))
    print_terminal_metrics(results, Path(output_dir), split="test")
    return summary


def predict_image(
    image_path: str | Path,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    device_name: str = "auto",
) -> dict[str, Any]:
    model, ckpt, device = load_checkpoint_model(checkpoint_path, device_name)
    threshold   = float(ckpt.get("threshold", 0.50))
    temperature = float(ckpt.get("temperature", 1.0))
    transform = build_transforms(int(ckpt["image_size"]))["eval"]
    # Mesma regra da avaliacao: o pre-processamento sai do checkpoint.
    recorte = construir_recorte(bool(ckpt.get("recortar_roi", False)),
                                ckpt.get("roi_dir"))
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        if recorte is not None:
            img = recorte(img, image_path)
        tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logit = model(tensor).squeeze()
        probability = float(torch.sigmoid(logit / max(temperature, 1e-3)).item())
    label = INDEX_TO_LABEL[int(probability >= threshold)]
    result = {
        "image_path": str(image_path),
        "probability_high_grade_or_cancer": probability,
        "threshold": threshold,
        "prediction": label,
        "recortado_pela_roi": bool(ckpt.get("recortar_roi", False)),
        "checkpoint": str(checkpoint_path),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result
