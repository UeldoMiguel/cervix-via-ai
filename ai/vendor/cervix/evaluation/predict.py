"""Inferencia sobre DataLoaders e avaliacao por split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils import ensure_dir, write_json
from .metrics import aggregate_case_predictions, binary_metrics, bootstrap_confidence_intervals

def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
) -> dict[str, Any]:
    
    model.eval()
    all_targets: list[float] = []
    all_probs: list[float] = []
    all_pids: list[str] = []
    T = max(temperature, 1e-3)
    with torch.no_grad():
        for images, batch_targets, batch_pids in loader:
            images = images.to(device)
            p_orig   = torch.sigmoid(model(images).squeeze(1)                         / T)
            p_hflip  = torch.sigmoid(model(torch.flip(images, dims=[3])).squeeze(1)   / T)
            p_vflip  = torch.sigmoid(model(torch.flip(images, dims=[2])).squeeze(1)   / T)
            p_hvflip = torch.sigmoid(model(torch.flip(images, dims=[2, 3])).squeeze(1)/ T)
            probs = ((p_orig + p_hflip + p_vflip + p_hvflip) / 4).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_targets.extend(batch_targets.numpy().tolist())
            all_pids.extend(list(batch_pids))
    return {
        "targets": np.asarray(all_targets, dtype=int),
        "probabilities": np.asarray(all_probs, dtype=float),
        "patient_ids": all_pids,
    }


def predict_loader_simple(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    
    model.eval()
    all_targets: list[float] = []
    all_probs: list[float] = []
    all_pids: list[str] = []
    with torch.no_grad():
        for images, batch_targets, batch_pids in loader:
            images = images.to(device)
            probs = torch.sigmoid(model(images).squeeze(1)).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_targets.extend(batch_targets.numpy().tolist())
            all_pids.extend(list(batch_pids))
    return {
        "targets": np.asarray(all_targets, dtype=int),
        "probabilities": np.asarray(all_probs, dtype=float),
        "patient_ids": all_pids,
    }


def evaluate_splits(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    device: torch.device,
    threshold: float,
    output_dir: str | Path,
    manifest: pd.DataFrame,
    bootstrap_iterations: int,
    seed: int,
    temperature: float = 1.0,
) -> dict[str, Any]:
    output_dir = ensure_dir(output_dir)
    results: dict[str, Any] = {}
    for split in ["val", "test", "external_test"]:
        if split not in loaders:
            continue
        pred = predict_loader(model, loaders[split], device, temperature=temperature)
        img_m = binary_metrics(pred["targets"], pred["probabilities"], threshold)
        ids, c_tgt, c_prob = aggregate_case_predictions(
            pred["patient_ids"], pred["targets"], pred["probabilities"])
        case_m = binary_metrics(c_tgt, c_prob, threshold)
        ci = bootstrap_confidence_intervals(c_tgt, c_prob, threshold, bootstrap_iterations, seed)
        pd.DataFrame({
            "patient_id": ids,
            "target": c_tgt,
            "probability_high_grade_or_cancer": c_prob,
            "prediction": (c_prob >= threshold).astype(int),
        }).to_csv(output_dir / f"{split}_case_predictions.csv", index=False)
        results[split] = {
            "image_level": img_m,
            "case_level": case_m,
            "case_level_confidence_intervals": ci,
        }
    results["case_distribution"] = (
        manifest.groupby(["split", "label"])["patient_id"]
        .nunique().rename("cases").reset_index().to_dict(orient="records")
    )
    write_json(output_dir / "evaluation_metrics.json", results)
    return results
