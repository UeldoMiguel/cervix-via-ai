"""Evaluate the active checkpoint on EVERY image of the IARC VIA manifest
(train + val + test, 293 images / 196 patients), case level, at the active
operating threshold — the figures the Overview's "Evidence" card shows.

Same inference recipe as the original evaluation (cervix.evaluation.predict):
evaluation transform, four-view flip TTA, sigmoid(logit / temperature)
averaged over the views, image probabilities averaged per patient. Writes
outputs/evidence_all_images.json.

Honesty: 205 of the 293 images (137 patients) are the model's own TRAINING
data, so "all images" figures are optimistic, not a generalization estimate;
the script also reports each split on its own so the held-out val/test
figures stay visible next to the pooled ones.

Usage:  python scripts/evaluate_all_images.py path/to/manifest.csv
        (or set CERVIX_IARC_MANIFEST)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import app.paths  # noqa: E402,F401  (puts ai/vendor on sys.path)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from app.inference.service import _get_model  # noqa: E402
from app.paths import ACTIVE_MODEL, CLASSIFICATION_THRESHOLD, OUTPUTS_DIR  # noqa: E402
from cervix.data.dataset import CervixImageDataset  # noqa: E402
from cervix.data.transforms import build_transforms  # noqa: E402
from cervix.evaluation.metrics import (  # noqa: E402
    aggregate_case_predictions, binary_metrics, bootstrap_confidence_intervals,
)
from cervix.evaluation.predict import predict_loader  # noqa: E402

#: The IARC manifest (image_path, patient_id, target, split) lives outside
#: this repo, next to the full image bank: pass its path as the argument or
#: set this environment variable.
MANIFEST_ENV = "CERVIX_IARC_MANIFEST"
KEYS = ("roc_auc", "sensitivity_recall", "specificity", "tp", "fn", "tn", "fp", "n")


def _case_metrics(df: pd.DataFrame, probs: np.ndarray, thr: float, boot: bool) -> dict:
    ids, tgt, prob = aggregate_case_predictions(
        df["patient_id"].astype(str).tolist(), df["target"].to_numpy(), probs)
    m = binary_metrics(tgt, prob, thr)
    out = {k: (float(m[k]) if isinstance(m[k], (float, np.floating)) else int(m[k])) for k in KEYS}
    if boot:
        ci = bootstrap_confidence_intervals(tgt, prob, thr, 2000, 42)
        out["ci95"] = {k: [float(ci[k]["lower_95"]), float(ci[k]["upper_95"])]
                       for k in ("roc_auc", "sensitivity_recall", "specificity")}
    return out


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(MANIFEST_ENV)
    if not arg:
        raise SystemExit(f"Pass the IARC manifest.csv path or set {MANIFEST_ENV}.")
    manifest_path = Path(arg)
    manifest = pd.read_csv(manifest_path)
    model, ckpt, device = _get_model()
    if ckpt.get("recortar_roi"):
        raise SystemExit("This script is for the full-frame (no ROI crop) `best` model.")
    tf = build_transforms(int(ckpt["image_size"]))["eval"]
    ds = CervixImageDataset(manifest, manifest_path.parent, transform=tf)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    pred = predict_loader(model, loader, device, temperature=float(ckpt.get("temperature", 1.0)))
    probs = pred["probabilities"]
    manifest = manifest.assign(probability=probs)

    thr = CLASSIFICATION_THRESHOLD
    result = {
        "model": ACTIVE_MODEL,
        "checkpoint": app.paths.CHECKPOINT_PATH.name,
        "threshold": thr,
        "manifest": manifest_path.name,
        "n_images": int(len(manifest)),
        "n_patients": int(manifest["patient_id"].nunique()),
        "all": _case_metrics(manifest, probs, thr, boot=True),
        "by_split": {
            s: _case_metrics(g, g["probability"].to_numpy(), thr, boot=False)
            for s, g in manifest.groupby("split")
        },
    }
    out = OUTPUTS_DIR / "evidence_all_images.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
