"""Thin adapter around the vendored `cervix` / `cervix_xai` packages.

Turns the existing, already-validated pipeline (checkpoint loading, ROI
cropping, classification, Grad-CAM++) into one importable call,
`assess_image`, that the API layer (Phase 3) will use. Nothing here
reimplements model, ROI, or CAM logic — see ai/vendor/PROVENANCE.md for what
is reused as-is and why.

Three deliberate departures from `cervix.legacy_gradcam.generate_gradcam_for_image`
and from a naive `predict_image` port, all found by smoke-testing this wrapper
against the checkpoint's own recorded test-set predictions before trusting it:

1. **Probability and Grad-CAM++ are computed on the SAME ROI-cropped tensor.**
   `generate_gradcam_for_image` always re-opens the image full-frame, which
   would silently disagree with `cervix.inference.predict_image`'s own
   (correctly ROI-cropped) probability for this checkpoint.

2. **4-view test-time augmentation (TTA)**, reusing the exact formula from
   `cervix.evaluation.predict.predict_loader` (orig + h-flip + v-flip +
   both-flips, sigmoid-averaged) — NOT the single forward pass
   `cervix.inference.predict_image` uses. The reported baseline metrics
   (`ai/evaluation/baseline_2026-09-07_1939/`) were produced via
   `evaluate_checkpoint` → `predict_loader`, which uses this TTA. A first
   version of this wrapper used a single forward pass and its probabilities
   were off by up to 0.046 from the checkpoint's own recorded predictions on
   these same demo images — silently reporting a different (and unvalidated)
   number than what the model's metrics describe. TTA closes that gap.

3. **Bounding box via `cervix_xai.detect_lesion_regions` + `estimate_cervix_roi`**,
   not the naive `cervix.legacy_gradcam.get_bbox` (global >=0.5 threshold).
   `detect_lesion_regions`'s own docstring documents exactly why: on this
   project's IARC test split, raw Grad-CAM++ peaks land in the outer 10% of
   the frame 75.7% of the time and outside the tissue 67.6% of the time
   (border/speculum artifact, not the lesion) — confirmed here too: an
   early version of this wrapper produced the identical corner bounding box
   `(352, 0, 383, 31)` for three different demo images before this fix.
   Masking the CAM by an estimated tissue ROI before thresholding is the
   already-implemented, already-measured fix; `get_bbox` is kept only as a
   fallback if `cervix_xai` is unavailable.

4. The heatmap is overlaid on the ACTUAL CROPPED image, not the letterboxed
   square the model's tensor is built from. An earlier version showed the
   square instead — the model's real input, in its own words — specifically
   to avoid a worse alternative: a naive `cv2.resize(heatmap, (w, h))`
   straight from the square onto the original rectangle stretches the grey
   padding bars along with the real content, misaligning the heatmap (this
   is the same class of bug `ai/vendor/PROVENANCE.md`'s "Fourth finding"
   documented as a carried, unfixed limitation). That trade-off is no
   longer necessary: `cervix_xai.utils.resize_from_letterbox` (re-vendored
   from upstream once it was fixed there, see ai/vendor/PROVENANCE.md) first
   crops the real content back out of the square, THEN resizes that
   sub-region onto the original dimensions — recovering the actual crop,
   letterbox bars and all, with no padding artifact and no distortion.

Saved-overlay content change (2026-09-25): `{image_id}_gradcam.png` — what
GET /gradcam/{image_id} serves under the "Grad-CAM++ overlay" label — now
holds the acetowhite (CIELAB) contour, not the Grad-CAM++ heatmap, per an
explicit product decision to standardize that slot on the same colorimetric
view already used for the demo image set's precomputed panels. The real
Grad-CAM++ heatmap (`heatmap` below) is still computed every call and still
drives `bbox` via `cervix_xai.detect_lesion_regions` — nothing about the
classification, bounding box, or the XAI multi-method panel (which still
shows genuine Grad-CAM++/Grad-CAM/Eigen-CAM) changed. Only the single
saved/served overlay image did. If a future need re-separates these again,
search for `_acetowhite_overlay` below.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .. import paths
from ..paths import ACTIVE_MODEL, CHECKPOINT_PATH, CLASSIFICATION_THRESHOLD, OUTPUTS_DIR, ROI_DIR

from cervix.data.transforms import build_transforms
from cervix.inference import load_checkpoint_model
from cervix.legacy_gradcam import GradCAM, get_bbox
from cervix.models.build import _gradcam_target_layer
from cervix.recorte import construir as construir_recorte
from cervix.utils import ensure_dir
from cervix.xai_bridge import cervix_xai
from cervix_xai.acetowhite import acetowhite_map, acetowhite_mask
from cervix_xai.detection import draw_mask_contour


def _acetowhite_overlay(raw_rgb: np.ndarray, roi_mask: np.ndarray | None) -> np.ndarray:
    """Cyan contour of the acetowhite (CIELAB) epithelium on the RAW,
    uncropped frame — same recipe and framing as the "XAI multi-method
    panel"'s own "Acetowhite epithelium (CIELAB)" cell (see
    `cervix_xai.viz`'s panel builder, which draws that cell with this exact
    same `draw_mask_contour(image_rgb, acetowhite_mask(...))` call on the
    same raw image + ROI mask) — reusing that function here, rather than a
    second hand-rolled cv2.findContours/drawContours, is what keeps the two
    pixel-identical instead of two independent reimplementations quietly
    drifting apart. Deliberately NOT computed on the ROI-cropped tensor
    image (`img_np` in `assess_image`): the panel shows the full frame, and
    acetowhite_map/acetowhite_mask (ai/vendor/cervix_xai/acetowhite.py)
    already restrict their own scoring to inside `roi_mask`, so cropping
    first would only throw away context without changing the contour."""
    score = acetowhite_map(raw_rgb, roi_mask)
    mask = acetowhite_mask(score, roi_mask, method="otsu")
    return draw_mask_contour(raw_rgb, mask, (0, 255, 255), thickness=2)

_MODEL_CACHE: dict[str, Any] = {}

_RESULT_TEXT = {
    "negative_or_low_grade": (
        "No high-risk pattern detected",
        "Routine follow-up per local screening protocol.",
    ),
    "high_grade_or_cancer": (
        "High-risk pattern",
        "Clinical evaluation / confirmatory colposcopy and biopsy recommended.",
    ),
}


def _get_model() -> tuple[Any, dict[str, Any], torch.device]:
    """Loads the frozen checkpoint once per process; every request reuses it."""
    if "model" not in _MODEL_CACHE:
        model, ckpt, device = load_checkpoint_model(CHECKPOINT_PATH, device_name="auto")
        _MODEL_CACHE.update(model=model, ckpt=ckpt, device=device)
    return _MODEL_CACHE["model"], _MODEL_CACHE["ckpt"], _MODEL_CACHE["device"]


def warm_up() -> dict[str, Any]:
    """Loads the checkpoint eagerly (call from the API's startup hook) so the
    first real request isn't the one paying for disk + CUDA init. Returns a
    small dict of facts worth logging/exposing via /health.
    """
    _, ckpt, device = _get_model()
    return {
        "checkpoint": CHECKPOINT_PATH.name,
        "architecture": ckpt["architecture"],
        "image_size": int(ckpt["image_size"]),
        "device": str(device),
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "active_model": ACTIVE_MODEL,
        "roi_crop": bool(ckpt.get("recortar_roi", False)),
    }


@dataclass
class AssessmentResult:
    """AI-assisted assessment — never a diagnosis. See project plan §10."""

    image_path: str
    label: str  # "negative_or_low_grade" | "high_grade_or_cancer"
    probability_high_grade: float
    threshold: float
    risk_category: str
    bounding_box: tuple[int, int, int, int] | None
    gradcam_overlay_path: str
    model_version: str
    roi_cropped: bool
    recommendation: str
    inference_seconds: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_image(image_path: str | Path, output_dir: str | Path | None = None) -> AssessmentResult:
    """Run the frozen baseline on one VIA image; return a structured result.

    `image_path` must already have a precomputed ROI mask under
    `data/roi_auto/<stem>.png` (see ai/vendor/PROVENANCE.md — this checkpoint
    was trained on ROI-cropped input, and there is no live SAM segmentation
    in this MVP). For now that means one of the frozen demo images in
    `data/demo/`.
    """
    started = time.perf_counter()
    image_path = Path(image_path)
    model, ckpt, device = _get_model()
    architecture = ckpt["architecture"]
    image_size = int(ckpt["image_size"])
    temperature = float(ckpt.get("temperature", 1.0))

    recorte = construir_recorte(bool(ckpt.get("recortar_roi", False)), ROI_DIR)
    with Image.open(image_path) as raw:
        raw = raw.convert("RGB")
        cropped = recorte(raw, image_path) if recorte is not None else raw

    # The actual (non-square) cropped image — what the Grad-CAM++ overlay
    # and bounding box are now shown on. Previously this was the LETTERBOXED
    # square (RedimensionarComLetterbox) the model's tensor is built from,
    # which put visible grey padding bars in the overlay and squeezed the
    # real content into a smaller sub-region of it ("gradcam colapsado").
    # The CAM itself is still computed on the square tensor below (that's
    # what the model saw) — resize_from_letterbox() undoes the padding
    # before display, cropping the real content back out of the square
    # first and only then resizing it, instead of stretching the padding
    # bars along with everything else the way a naive
    # cv2.resize(heatmap, (w, h)) would (see ai/vendor/cervix_xai/utils.py's
    # own docstring for the bug this was fixed upstream).
    img_np = np.asarray(cropped)
    tensor = build_transforms(image_size)["eval"](cropped).unsqueeze(0).to(device)

    # 4-view TTA — same formula as cervix.evaluation.predict.predict_loader,
    # which is what produced the reported baseline metrics. See module
    # docstring point 2 for why a single forward pass is not used here.
    T = max(temperature, 1e-3)
    with torch.no_grad():
        p_orig = torch.sigmoid(model(tensor).squeeze(1) / T)
        p_hflip = torch.sigmoid(model(torch.flip(tensor, dims=[3])).squeeze(1) / T)
        p_vflip = torch.sigmoid(model(torch.flip(tensor, dims=[2])).squeeze(1) / T)
        p_hvflip = torch.sigmoid(model(torch.flip(tensor, dims=[2, 3])).squeeze(1) / T)
        probability = float(((p_orig + p_hflip + p_vflip + p_hvflip) / 4).item())

    label = (
        "high_grade_or_cancer"
        if probability >= CLASSIFICATION_THRESHOLD
        else "negative_or_low_grade"
    )

    if cervix_xai is not None:
        heatmap_square = cervix_xai.compute_cam(
            model, architecture, tensor,
            method="gradcam++", positive=bool(label == "high_grade_or_cancer"),
        )
        from cervix_xai.utils import resize_from_letterbox
        heatmap = resize_from_letterbox(heatmap_square, img_np.shape[0], img_np.shape[1])
    else:
        target_layer = _gradcam_target_layer(model, architecture)
        gradcam = GradCAM(model, target_layer)
        heatmap = gradcam.generate(tensor)
        gradcam.remove_hooks()

    if cervix_xai is not None:
        # Mask the CAM by an estimated tissue ROI before thresholding — see
        # module docstring point 3 for why the naive get_bbox() below is not
        # used when cervix_xai is available (it anchors on border artifacts).
        regions = cervix_xai.detect_lesion_regions(
            heatmap, roi_mask=cervix_xai.estimate_cervix_roi(img_np), min_methods=1,
        )
        bbox = max(regions, key=lambda r: r["score"])["bbox"] if regions else None
    else:
        bbox = get_bbox(heatmap, threshold=0.5)

    # Saved/served overlay is the acetowhite (CIELAB) contour on the raw
    # frame, not `_overlay_heatmap(img_np, heatmap, bbox=bbox)` — see this
    # module's own docstring, "Saved-overlay content change (2026-09-25)".
    roi_mask_path = ROI_DIR / f"{image_path.stem}.png"
    roi_mask = (
        np.asarray(Image.open(roi_mask_path).convert("L")) > 127
        if roi_mask_path.exists() else None
    )
    overlay = _acetowhite_overlay(np.asarray(raw), roi_mask)

    out_dir = ensure_dir(Path(output_dir) if output_dir else OUTPUTS_DIR / "gradcam")
    overlay_path = out_dir / f"{image_path.stem}_gradcam.png"
    Image.fromarray(overlay).save(overlay_path)

    risk_category, recommendation = _RESULT_TEXT[label]
    roi_cropped = bool(
        recorte is not None and recorte._cache.get(image_path.stem) is not None
    )

    return AssessmentResult(
        image_path=str(image_path),
        label=label,
        probability_high_grade=probability,
        threshold=CLASSIFICATION_THRESHOLD,
        risk_category=risk_category,
        bounding_box=bbox,
        gradcam_overlay_path=str(overlay_path),
        model_version=CHECKPOINT_PATH.stem,
        roi_cropped=roi_cropped,
        recommendation=recommendation,
        inference_seconds=round(time.perf_counter() - started, 3),
    )
