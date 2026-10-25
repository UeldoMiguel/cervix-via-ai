"""Ensemble dos modelos de cada dobra da validação cruzada.

Os 5 modelos treinados em `crossval.py` eram descartados (`del modelo`) logo
depois de servir a própria dobra. Isso desperdiça um ensemble pronto: cada um
treinou em ~85% dos casos com composição diferente, e a média das 5
probabilidades tende a bater qualquer um sozinho, sem custo de treino extra —
o custo já foi pago.

Diferença importante em relação às métricas fora-da-dobra do crossval: ali
cada CASO é avaliado pelo modelo que não o viu (não enviesado, mas nenhum
modelo isolado). Aqui, para uma imagem NOVA (fora dos 196 casos), nenhum dos 5
modelos é "o certo" — todos são igualmente válidos, e a média dos 5 é a
melhor aposta disponível.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from ..config import DEFAULT_DATA_DIR, DEFAULT_MANIFEST, INDEX_TO_LABEL
from ..data.dataset import load_manifest
from ..data.loaders import create_dataloaders
from ..data.transforms import build_transforms
from ..inference import load_checkpoint_model
from ..utils import ensure_dir, select_device, write_json
from .metrics import (
    aggregate_case_predictions, binary_metrics, bootstrap_confidence_intervals,
)
from .predict import predict_loader


def _achar_checkpoints(ensemble_dir: str | Path) -> list[Path]:
    """Checkpoints `fold_*.pt` de uma pasta, em ordem de dobra."""
    pasta = Path(ensemble_dir)
    achados = sorted(pasta.glob("fold_*.pt"),
                     key=lambda p: int(p.stem.split("_")[-1]))
    if not achados:
        raise FileNotFoundError(
            f"Nenhum checkpoint 'fold_*.pt' em {pasta}. "
            "Rode 'crossval' antes — ele grava um por dobra.")
    return achados


def load_ensemble(
    ensemble_dir: str | Path, device_name: str = "auto",
) -> tuple[list[tuple[nn.Module, float, float]], torch.device]:
    """Carrega os N modelos da pasta, cada um com seu limiar e temperatura."""
    caminhos = _achar_checkpoints(ensemble_dir)
    device = select_device(device_name)
    modelos: list[tuple[nn.Module, float, float]] = []
    for caminho in caminhos:
        modelo, ckpt, _ = load_checkpoint_model(caminho, device_name)
        modelos.append((modelo, float(ckpt.get("threshold", 0.5)),
                        float(ckpt.get("temperature", 1.0))))
    print(f"Ensemble: {len(modelos)} modelo(s) de {ensemble_dir}")
    return modelos, device


def predict_ensemble_image(
    image_path: str | Path,
    ensemble_dir: str | Path,
    image_size: int,
    device_name: str = "auto",
) -> dict[str, Any]:
    """Probabilidade média do ensemble numa única imagem."""
    modelos, device = load_ensemble(ensemble_dir, device_name)
    transform = build_transforms(image_size)["eval"]
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)

    probs, limiares = [], []
    with torch.no_grad():
        for modelo, limiar, temperatura in modelos:
            logit = modelo(tensor).squeeze()
            probs.append(float(torch.sigmoid(logit / max(temperatura, 1e-3)).item()))
            limiares.append(limiar)

    prob_media = float(np.mean(probs))
    # Média dos limiares de cada dobra: nenhuma delas viu as outras 4 durante
    # o treino, então não há um limiar "correto" único — a média é o
    # compromisso razoável entre os 5 pontos de operação escolhidos.
    limiar_medio = float(np.mean(limiares))
    label = INDEX_TO_LABEL[int(prob_media >= limiar_medio)]

    resultado = {
        "image_path": str(image_path),
        "probability_high_grade_or_cancer": prob_media,
        "probabilities_by_fold": probs,
        "threshold": limiar_medio,
        "prediction": label,
        "n_models": len(modelos),
        "ensemble_dir": str(ensemble_dir),
    }
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    return resultado


def evaluate_ensemble(
    ensemble_dir: str | Path,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path | None = None,
    batch_size: int = 8,
    bootstrap_iterations: int = 500,
    split: str = "test",
    seed: int = 42,
) -> dict[str, Any]:
    """Avalia o ensemble num split do manifesto — média das probabilidades
    calibradas de cada dobra, métricas sobre a média.
    """
    modelos, device = load_ensemble(ensemble_dir, device_name="auto")
    manifesto = load_manifest(manifest_path)
    _, ckpt0, _ = load_checkpoint_model(_achar_checkpoints(ensemble_dir)[0])
    image_size = int(ckpt0["image_size"])

    loaders = create_dataloaders(manifesto, image_root, image_size, batch_size,
                                 num_workers=2 if torch.cuda.is_available() else 0)
    if split not in loaders:
        raise ValueError(f"Split '{split}' não existe no manifesto.")

    todas_probs, limiares, ids_ref, alvos_ref = [], [], None, None
    for modelo, limiar_dobra, temperatura in modelos:
        pred = predict_loader(modelo, loaders[split], device, temperature=temperatura)
        ids, alvo, prob = aggregate_case_predictions(
            pred["patient_ids"], pred["targets"], pred["probabilities"])
        if ids_ref is None:
            ids_ref, alvos_ref = ids, alvo
        elif list(ids) != list(ids_ref):
            raise RuntimeError(
                "Ordem de casos divergiu entre modelos do ensemble — o "
                "DataLoader não é determinístico o bastante para agregar.")
        todas_probs.append(prob)
        limiares.append(limiar_dobra)

    prob_media = np.mean(np.stack(todas_probs, axis=0), axis=0)
    # Média dos limiares de cada dobra — NÃO reotimizado no split avaliado.
    # Cada limiar veio da validação interna da própria dobra; escolher um
    # novo em cima do split de teste/val reintroduziria o mesmo viés
    # otimista que o desenho aninhado do crossval existe para evitar (ver
    # docstring de crossval.py sobre o gap AUC 0,89 val vs 0,79 teste).
    limiar = float(np.mean(limiares))
    metricas = binary_metrics(alvos_ref, prob_media, limiar)
    ic = bootstrap_confidence_intervals(alvos_ref, prob_media, limiar,
                                        iterations=bootstrap_iterations, seed=seed)

    resumo = {
        "ensemble_dir": str(ensemble_dir), "n_models": len(modelos),
        "split": split, "n_casos": int(len(ids_ref)), "threshold": float(limiar),
        "metrics": metricas, "confidence_intervals": ic,
    }
    if output_dir is not None:
        output_dir = ensure_dir(output_dir)
        write_json(output_dir / f"ensemble_evaluation_{split}.json", resumo)

    print(f"\nEnsemble ({len(modelos)} modelos) — split '{split}', "
          f"{len(ids_ref)} casos:")
    for chave in ("roc_auc", "f1", "sensitivity_recall", "specificity",
                  "balanced_accuracy"):
        if chave not in metricas:
            continue
        faixa = ic.get(chave, {})
        lo, hi = faixa.get("lower_95"), faixa.get("upper_95")
        extra = f"   IC95% [{lo:.3f}, {hi:.3f}]" if lo is not None else ""
        print(f"  {chave:22} {metricas[chave]:.4f}{extra}")
    if output_dir is not None:
        print(f"\n  resumo: {output_dir / f'ensemble_evaluation_{split}.json'}")
    return resumo
