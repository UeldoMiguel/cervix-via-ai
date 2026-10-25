"""Metricas binarias, agregacao por caso, bootstrap e limiar otimo."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)

def binary_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    preds = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    m: dict[str, Any] = {
        "n": int(len(targets)),
        "threshold": float(threshold),
        "accuracy": accuracy_score(targets, preds),
        "balanced_accuracy": balanced_accuracy_score(targets, preds),
        "sensitivity_recall": recall_score(targets, preds, zero_division=0),
        "specificity": specificity,
        "precision_ppv": precision_score(targets, preds, zero_division=0),
        "npv": npv,
        "f1": f1_score(targets, preds, zero_division=0),
        "brier_score": brier_score_loss(targets, probabilities),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if len(np.unique(targets)) == 2:
        m["roc_auc"] = roc_auc_score(targets, probabilities)
        m["average_precision"] = average_precision_score(targets, probabilities)
    else:
        m["roc_auc"] = float("nan")
        m["average_precision"] = float("nan")
    return m


def aggregate_case_predictions(
    patient_ids: list[str],
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    grouped: dict[str, dict] = {}
    for pid, tgt, prob in zip(patient_ids, targets, probabilities):
        bucket = grouped.setdefault(pid, {"target": int(tgt), "probs": []})
        if bucket["target"] != int(tgt):
            raise ValueError(f"Rótulos conflitantes: {pid}")
        bucket["probs"].append(float(prob))
    ids = sorted(grouped)
    case_targets = np.array([grouped[k]["target"] for k in ids], dtype=int)
    case_probs = np.array([np.mean(grouped[k]["probs"]) for k in ids], dtype=float)
    return ids, case_targets, case_probs


def bootstrap_confidence_intervals(
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.50,
    iterations: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    if iterations <= 0 or len(np.unique(targets)) < 2:
        return {}
    rng = np.random.default_rng(seed)
    names = ["roc_auc", "average_precision", "sensitivity_recall", "specificity",
             "precision_ppv", "npv", "f1", "balanced_accuracy", "brier_score"]
    samples: dict[str, list[float]] = {n: [] for n in names}
    for _ in range(iterations):
        ix = rng.integers(0, len(targets), size=len(targets))
        s_tgt = targets[ix]
        if len(np.unique(s_tgt)) < 2:
            continue
        vals = binary_metrics(s_tgt, probabilities[ix], threshold)
        for n in names:
            v = float(vals[n])
            if np.isfinite(v):
                samples[n].append(v)
    return {
        n: {"lower_95": float(np.percentile(v, 2.5)), "upper_95": float(np.percentile(v, 97.5))}
        for n, v in samples.items() if v
    }


def optimize_threshold(
    targets: np.ndarray,
    probabilities: np.ndarray,
    min_sensitivity: float = 0.80,
) -> tuple[float, float]:
    
    if np.isnan(probabilities).any():
        raise RuntimeError("NaN em probabilidades durante optimize_threshold")

    best_t, best_score = 0.35, -1.0
    for t in np.arange(0.05, 0.95, 0.01):
        m = binary_metrics(targets, probabilities, float(t))
        if m["sensitivity_recall"] < min_sensitivity:
            continue
        score = m["f1"]
        if score > best_score:
            best_score, best_t = score, float(t)
    
    if best_score < 0:
        for t in np.arange(0.05, 0.95, 0.01):
            m = binary_metrics(targets, probabilities, float(t))
            if m["sensitivity_recall"] >= 0.5:
                best_t = float(t)
                best_score = m["f1"]
                break

    return best_t, best_score
