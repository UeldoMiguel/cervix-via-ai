# Provenance of `ai/vendor/cervix/`

This directory is a **read-only, unmodified copy** of the `cervix` Python package
from the separate, ongoing dissertation project at
`C:\Users\ueldo\Desktop\RESNET+GRADCAM\cervix` (PPG Computação Aplicada,
Unisinos — Miguel Plentz), copied on 2026-09-12 with the author's explicit
permission for this course prototype. `cervix_xai/utils.py` and
`cervix_xai/pipeline.py` were re-synced from the source project on 2026-09-13
to pull in exactly one upstream fix (`resize_from_letterbox`, see "Fourth
finding" below, now resolved) — diffed against the source project first to
confirm nothing else came along with it.

**Do not edit files under `cervix/` in place.** If a behavior needs to change
for the API/course project, wrap it in `app/inference/` (or another `app/`
module) instead of modifying the vendored copy — this keeps the two projects
independently reproducible and avoids silently diverging from the dissertation
results this course project cites.

## Frozen baseline checkpoint

`ai/checkpoints/best_model_2026-09-07_1939.pt` is a copy of
`outputs/train_2026-09-07_1939/best_model.pt` from the same source project.

**Why this run, not the most recent one:** the dissertation project has 10
completed training runs (2026-09-07 through 2026-09-12); several are visibly
degenerate (specificity = 0 or ROC-AUC < 0.5 — collapsed models from earlier
architecture/hyperparameter experiments) and were excluded outright. Among the
remaining runs, this one has the best ROC-AUC (0.861), average precision
(0.835) and Brier score (0.181) at the case level on the held-out test split —
the three *threshold-independent* quality signals. See
`ai/evaluation/baseline_2026-09-07_1939/evaluation_metrics.json` for the full
table (all splits, image- and case-level, with 95% CIs).

**Threshold caveat — RESOLVED (see `ai/evaluation/baseline_2026-09-07_1939/threshold_retuning.md`
for the full methodology and comparison table):** the checkpoint's saved
`threshold` (0.44) was tuned on a single 29-case validation split and is
flagged `"provisorio": True` inside its own metadata; at that threshold,
case-level test sensitivity was only 0.545. Using the project's own
`cervix.limiar` module (`spec_sens` criterion, `sens_minima=0.90`, fit on the
validation split only, applied unchanged to test), the re-tuned operating
threshold is **0.38**, giving test sensitivity 0.909 (95% CI 0.587–0.998) at
specificity 0.579 (95% CI 0.335–0.797). **`app/inference/` must call the
model with threshold=0.38 explicitly, not the checkpoint's own saved 0.44** —
see the retuning note for why and for the honest caveat about CI width at
n=11 positives.

## Checkpoint training configuration (from the checkpoint's own metadata)

```
architecture   : efficientnet_b4
dropout        : 0.2
image_size     : 384
recortar_roi   : True   (trained on ROI-cropped images)
roi_dir        : outputs/roi_auto   (293 masks, SAM-generated)
batch_size     : 4  (micro-batch 4, no gradient accumulation)
temperature    : 0.9322  (post-hoc calibration)
labels         : [negative_or_low_grade, high_grade_or_cancer]
target         : IARC expert provisional impression: high-grade lesion or cancer
```

## Critical design constraint this checkpoint imposes on the API

`recortar_roi = True` means this model was **trained on ROI-cropped images**,
not full frames. `cervix.recorte.RecorteROI` (used by both `evaluate_checkpoint`
and `predict_image` in `cervix/inference.py`) crops an image **only if a
pre-generated mask PNG already exists** at `<roi_dir>/<image_stem>.png`. There
is **no on-the-fly SAM segmentation** inside `predict_image` — for any image
without a precomputed mask, the crop step silently returns the image
unchanged (this is intentional upstream behavior: "nunca é catastrófico", see
`recorte.py`), which means the model would silently run **off-distribution**
(full frame instead of the crop it was trained on) for any genuinely new image,
with no error and a quietly worse prediction.

**Fourth finding, from building `app/inference/service.py` — carried for a
while, RESOLVED 2026-09-13:** even with `cervix_xai.detect_lesion_regions`
masking Grad-CAM++ by an estimated tissue ROI (see `cam.py`'s own docstring:
raw peaks land outside tissue 67.6% of the time on this project's test
split), the wrapper's smoke test visually confirmed a residual corner
hot-spot in the letterbox-padding region on more than one of the original 4
demo images. Root cause, found once actually investigated rather than
worked around: the CAM was computed correctly on the model's square,
letterboxed input, but this wrapper then displayed it on that SAME
letterboxed square (padding bars and all) — a deliberate choice at the
time, to sidestep a worse alternative (`cv2.resize(heatmap, (w, h))`
straight from the square onto the original rectangle, which stretches the
padding bars along with the real content and misaligns everything). The
sibling dissertation project hit the identical symptom independently and
fixed it properly: `cervix_xai.utils.resize_from_letterbox` crops the real
content back out of the square FIRST, then resizes only that onto the
original dimensions — recovering the crop with no padding artifact and no
distortion. Re-vendored into this project's `ai/vendor/cervix_xai/` the
same day and adopted in `app/inference/service.py`: the Grad-CAM++ overlay
and bounding box are now shown on the actual cropped image, not the
letterboxed square, and the corner artifact this section used to describe
no longer appears (re-verified across all 15 current demo images via
`tests/test_inference_smoke.py`). Improving the underlying tissue-ROI
heuristic itself (rather than this specific letterbox-display bug) remains
dissertation-level XAI work and out of scope here.

**Resolution adopted for this course project (§14 of the project plan):** the
MVP demo deliberately uses a small, fixed, pre-selected set of demo images.
Their ROI masks must be generated **once, ahead of time**, via the existing
batch command (`python cervix_train.py roi-sam`, run against the demo image
set) and the resulting masks copied into this repo's `data/roi_auto/` — never
generated live during the demo. This is documented as a known limitation of
the reused inference code for genuinely novel, non-precomputed uploads (e.g. a
real device capture in a future, non-MVP iteration would need a live SAM call
added to `app/preprocessing/`, which is out of scope for this semester — see
plan §24, P3).
