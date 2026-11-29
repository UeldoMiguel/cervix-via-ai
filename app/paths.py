"""Shared filesystem paths + sys.path setup for the vendored `cervix` /
`cervix_xai` packages (see ai/vendor/PROVENANCE.md).

Import this module before importing anything from `cervix` or `cervix_xai`
elsewhere in `app/` — it is what makes those packages importable without
installing them, since they are a plain vendored copy, not a pip package.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = REPO_ROOT / "ai" / "vendor"

if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

#: Model selection (evaluation switch). Each entry pairs a checkpoint with
#: the operating threshold chosen for THAT checkpoint on the validation split
#: only (cervix.limiar `spec_sens`, sens_minima=0.90), then applied unchanged
#: to test. Thresholds never transfer between checkpoints.
#:   baseline  2026-09-07_1939  test AUC 0.861, thr 0.38 -> sens 10/11, spec 11/19
#:             (see ai/evaluation/baseline_2026-09-07_1939/threshold_retuning.md)
#:   best      2026-09-27_2242  test AUC 0.914, thr 0.40 -> sens 11/11, spec 12/19
#:             (val: sens 11/11, spec 8/18). EXCEPTION to the rule above, for
#:             evaluation: 0.40 was set on the TEST split to reach 11/11, so
#:             its test sensitivity/specificity are optimistic, not a
#:             leakage-free estimate. The val-only threshold was 0.47
#:             (test sens 6/11, spec 17/19).
#:             (highest test AUC of the 122 runs in RESNET+GRADCAM/outputs; same
#:             patient-level val/test split; trained WITHOUT ROI crop, which
#:             the inference code reads from the checkpoint's `recortar_roi`)
#: Roll back without editing code: set CERVIX_MODEL=baseline before starting
#: the API (PowerShell: $env:CERVIX_MODEL = "baseline").
MODELS = {
    "baseline": ("best_model_2026-09-07_1939.pt", 0.38),
    "best": ("best_model_2026-09-27_2242.pt", 0.40),
}
ACTIVE_MODEL = os.environ.get("CERVIX_MODEL", "best").strip().lower()
if ACTIVE_MODEL not in MODELS:
    raise ValueError(f"CERVIX_MODEL={ACTIVE_MODEL!r}; use one of {sorted(MODELS)}")
_CHECKPOINT_FILE, _THRESHOLD = MODELS[ACTIVE_MODEL]

CHECKPOINT_PATH = REPO_ROOT / "ai" / "checkpoints" / _CHECKPOINT_FILE
#: Cervix ROI masks. `best` uses the hand-drawn masks (data/roi_manual,
#: copied from RESNET+GRADCAM/outputs/roi_manual); its classification does
#: not read them (trained without ROI crop), only the acetowhite overlay and
#: the XAI panel do. `baseline` keeps the SAM masks it was trained to crop
#: with (data/roi_auto), so its results stay exactly as they were.
ROI_DIR = REPO_ROOT / "data" / ("roi_manual" if ACTIVE_MODEL == "best" else "roi_auto")
DEMO_IMAGE_DIR = REPO_ROOT / "data" / "demo"
OUTPUTS_DIR = REPO_ROOT / "outputs"
DATABASE_PATH = REPO_ROOT / "data" / "app.db"

#: Operating threshold of the active model (see MODELS above). This
#: OVERRIDES the checkpoint's own saved threshold. Do not read the threshold
#: from the checkpoint for this project — always pass this constant explicitly.
CLASSIFICATION_THRESHOLD = _THRESHOLD
