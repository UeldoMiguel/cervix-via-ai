"""On-demand multi-method explainability panel for one demo image.

The same `cervix_xai.explain_image` + `save_explanation_panel` tool already
used to select the high-consensus demo images themselves (see
app/demo_registry.py's own docstring, stage 3) — Grad-CAM++, Grad-CAM and
Eigen-CAM run independently, their consensus region and acetowhite overlap
drawn side by side, IG/ROAD disabled here for speed (on-demand, not a
batch analysis run).

Deliberately runs on the RAW image + its precomputed SAM ROI mask, NOT the
ROI-cropped input `app/inference/service.py`'s own classification uses.
That is what makes the panel's `roi_leakage_*` figures meaningful (how much
of each method's attention falls OUTSIDE the tissue) — once an image is
already cropped tight to that same tissue, "leakage outside it" is close to
undefined. The trade-off: the probability this panel shows is the model's
score on the full, uncropped frame, which can differ slightly from the
official ROI-cropped classification shown elsewhere on the page (both are
genuine numbers, answering different questions — not a bug, and disclosed
in the panel's own caption in the UI rather than silently picked between).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: the API renders PNGs, never opens a window
import matplotlib.pyplot as plt

from cervix.data.transforms import build_transforms
from cervix_xai import XAIConfig, explain_image, save_explanation_panel

from .inference.service import _get_model
from .paths import CLASSIFICATION_THRESHOLD, OUTPUTS_DIR, ROI_DIR

#: IG and ROAD are for fidelity analysis, not shown by save_explanation_panel's
#: consensus/leakage view, and cost several extra forward passes each — off
#: here so this stays fast enough to generate on a live page request.
#: HiResCAM added (before Eigen-CAM): a class-specific method, so it also
#: enters the consensus regions and the MERGE panels; Eigen-CAM stays the
#: class-agnostic control.
_CONFIG = XAIConfig(
    methods=("gradcam++", "gradcam", "hirescam", "eigencam"),
    with_ig=False, with_road=False,
)


def generate_xai_panel(image_path: str | Path, image_id: str, output_dir: Path | None = None) -> Path:
    """Build the panel for `image_id` and save it as one PNG; returns the path."""
    model, ckpt, device = _get_model()
    architecture = ckpt["architecture"]
    image_size = int(ckpt["image_size"])

    roi_mask_path = ROI_DIR / f"{image_id}.png"
    explanation = explain_image(
        model=model,
        image_path=image_path,
        image_size=image_size,
        architecture=architecture,
        device=device,
        build_transforms_fn=build_transforms,
        threshold=CLASSIFICATION_THRESHOLD,
        config=_CONFIG,
        roi_mask=roi_mask_path if roi_mask_path.exists() else None,
        conformal=None,
    )

    out_dir = Path(output_dir) if output_dir else OUTPUTS_DIR / "xai_panel"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_id}_xai.png"
    # Dark panel (black background, light text) to match the dashboard's
    # dark theme; scoped with rc_context so no other figure is affected.
    with plt.style.context("dark_background"), plt.rc_context({
        "figure.facecolor": "black",
        "axes.facecolor": "black",
        "savefig.facecolor": "black",
        "savefig.edgecolor": "black",
    }):
        save_explanation_panel(explanation, out_path)
    return out_path
