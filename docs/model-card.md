# Model card — Cervix-VIA AI classifier

> Frozen baseline. All numbers below are measured from
> `ai/evaluation/baseline_2026-09-07_1939/evaluation_metrics.json` and
> `threshold_retuning.md` — nothing here is estimated or invented (Rule 1).

## Intended use

AI-**assisted** decision support for Visual Inspection with Acetic Acid (VIA)
cervical screening: a probability, a binary risk category, a Grad-CAM++
explanation, and a plain-language recommendation to seek clinical
correlation. **Not** for automated referral, treatment, or discharge
decisions. A clinician reviews every result; the AI never closes the loop.

## Out-of-scope

Individual clinical diagnosis; multi-class grading (LSIL/HSIL/CIN1-3
granularity); use on images without a precomputed ROI mask (see
`ai/vendor/PROVENANCE.md`); any deployment on real patient data without
IRB/ethics-committee review and informed consent; use as a standalone
screening test outside a supervised academic/pilot context.

## Model

EfficientNet-B4 (ImageNet-pretrained, torchvision), transfer-learned head
(Dropout → Linear(256) → ReLU → Dropout → Linear(1)), trained on ROI-cropped
384×384 letterboxed input (`recortar_roi=True`, masks from `outputs/roi_auto`,
SAM-based automatic segmentation). Inference in this repo additionally
applies 4-view test-time augmentation (orig + h-flip + v-flip + both),
matching the formula the reported metrics were computed with
(`cervix.evaluation.predict.predict_loader`).

## Target

Binary: `high_grade_or_cancer` (1) vs. `negative_or_low_grade` (0), derived
from the IARC dataset's own field, `Provisional diagnosis` — i.e., the
expert colposcopic/cervicographic impression recorded at acquisition time,
not a separate biopsy-confirmed histopathology label for every case. This is
a real, not simulated, label — but it is an **impression**, not a
confirmed diagnosis, which is itself a data-quality ceiling worth stating
plainly.

## Data

IARC Cervical Cancer Image Bank, "After acetic acid" subset: 293 images,
196 patients/cases. Patient-level, doubly-stratified 70/15/15 split
(`cervix.data` — `assign_case_splits`), so no patient's images appear in
more than one split; the frozen checkpoint's own splits are 205 train / 51
val / 37 images at the image level, and 137/29/30 cases at the patient
level for train/val/test respectively. No cropping, no synthetic
augmentation of the underlying image set beyond standard geometric/color
transforms at train time.

## Metrics — frozen checkpoint `2026-09-07_1939`, test split (measured, not estimated)

Threshold-independent (case level, n=30, 11 positive):

| Metric | Value |
|---|---|
| ROC-AUC | 0.861 |
| Average precision | 0.835 |
| Brier score | 0.181 |

At the **re-tuned operating threshold (0.38)**, chosen via `cervix.limiar`'s
`spec_sens` criterion (`sens_minima=0.90`) fit on the validation split only,
applied unchanged to test (see `ai/evaluation/baseline_2026-09-07_1939/threshold_retuning.md`):

| Metric | Value | 95% CI |
|---|---|---|
| Sensitivity | 0.909 | [0.587, 0.998] |
| Specificity | 0.579 | [0.335, 0.797] |
| F1 | 0.690 | — |

At the checkpoint's own saved (provisional) threshold of 0.44, for
comparison: sensitivity 0.545, specificity 0.947, F1 0.667 — much higher
specificity, but sensitivity too low for a screening/triage framing, which
is exactly why the threshold was re-tuned rather than left as-is.

**Read the CI width as the headline finding, not the point estimate**: with
only 11 positive cases in the test split, the sensitivity estimate can move
by roughly one case per ~9 percentage points. This is a feasibility signal on
a small academic dataset, not a validated clinical-grade performance claim —
contrast the Nature reference (Ouh et al. 2024), a multicenter trial on 400
held-out images (200/200) drawn from a 33,531-image pool.

## Explainability

Grad-CAM++ (`cervix_xai.compute_cam`), with bounding boxes derived from
`cervix_xai.detect_lesion_regions` masked by an estimated tissue ROI
(`estimate_cervix_roi`) rather than a raw global threshold — the raw
approach was measured (by this same codebase) to anchor on border/speculum
artifacts 67.6% of the time on this project's test split. Even with that
mitigation, this session's own smoke test found a residual letterbox-corner
artifact on at least one of the four demo images (see
`ai/vendor/PROVENANCE.md`, finding 4) — Grad-CAM output here is an
**interpretation aid**, not proof that the model is looking at the correct
tissue, and is presented to the user with that caveat on every screen.

## Ethical considerations

Explainability: Grad-CAM++ shown alongside every classification, with an
explicit "interpretation aid, not causal proof" caveat in the UI copy.
Human oversight: every result is framed as "AI-assisted assessment," never
"diagnosis"; the dashboard's own motto is "the decision is clinical." No
autonomous action (referral, treatment) is ever taken by the system.
Data minimization: only pseudonymous case identifiers are stored (§ Privacy,
`docs/privacy.md`) — no real patient identifiers exist anywhere in this
repository or its demo data.

## Caveats & limitations

Small dataset (293 images/196 patients) limits generalization and widens
confidence intervals; binary-only classification (no LSIL/HSIL granularity);
label is a provisional colposcopic impression, not confirmed histopathology
for every case; Grad-CAM localization is imperfect (see above); no
prospective validation; the frozen checkpoint requires a precomputed ROI
mask, so it cannot yet classify a genuinely new, non-precomputed image
end-to-end (P3 in the project plan — live SAM segmentation).
