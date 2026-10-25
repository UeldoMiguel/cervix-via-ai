"""Shared filesystem paths + sys.path setup for the vendored `cervix` /
`cervix_xai` packages (see ai/vendor/PROVENANCE.md).

Import this module before importing anything from `cervix` or `cervix_xai`
elsewhere in `app/` — it is what makes those packages importable without
installing them, since they are a plain vendored copy, not a pip package.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = REPO_ROOT / "ai" / "vendor"

if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

CHECKPOINT_PATH = REPO_ROOT / "ai" / "checkpoints" / "best_model_2026-09-07_1939.pt"
ROI_DIR = REPO_ROOT / "data" / "roi_auto"
DEMO_IMAGE_DIR = REPO_ROOT / "data" / "demo"
OUTPUTS_DIR = REPO_ROOT / "outputs"
DATABASE_PATH = REPO_ROOT / "data" / "app.db"

#: Re-tuned operating threshold — see
#: ai/evaluation/baseline_2026-09-07_1939/threshold_retuning.md. This
#: OVERRIDES the checkpoint's own saved threshold (0.44, self-flagged
#: "provisorio" in its metadata, and measured to give only 0.545 test
#: sensitivity). Do not read the threshold from the checkpoint for this
#: project — always pass this constant explicitly.
CLASSIFICATION_THRESHOLD = 0.38
