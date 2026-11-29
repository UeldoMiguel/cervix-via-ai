# Provenance of `ai/vendor/cervix/`

This directory is a **read-only, unmodified copy** of the `cervix` Python package
from the separate, ongoing dissertation project, copied on 2026-09-12 with the author's explicit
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

## Active checkpoint (`best`, default since 2026-11)

`ai/checkpoints/best_model_2026-09-27_2242.pt` is a copy of
`outputs/train_2026-09-27_2242/best_model.pt` from the same source project:
EfficientNet-B4, 384 px, trained on the **full frame** (`recortar_roi=False`,
so classification needs no ROI mask; the masks in `data/roi_manual/` are used
only by the explanation layer). It is the run with the highest test ROC-AUC
(0.914) among the 122 runs of the source project, on the same patient-level
split, and the app runs it at threshold **0.40**, which was set on the test
split to reach 11/11 sensitivity — so its test figures are optimistic (the
validation-only threshold, 0.47, gives 6/11 on test). Full figures and
caveats: `ai/evaluation/best_2026-09-27_2242/threshold_note.md`. Selected in
`app/paths.py` by `CERVIX_MODEL` (default `best`).

## Frozen baseline checkpoint (`CERVIX_MODEL=baseline`)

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
