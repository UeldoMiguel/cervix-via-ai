# Frozen demo image sets

The demo set follows the active model (`CERVIX_MODEL` in `app/paths.py`):
the `best` model (default) uses the set below; the `baseline` model uses the
original set further down, unchanged. Both sets stay on disk and both are
served by the API, so exams recorded with either set keep their images in
Examination History after a switch.

## Set for the `best` model (2026-09-27_2242, threshold 0.40, no ROI crop)

**For evaluation, chosen for optimized results:** all 12 come from that
model's **training** patients, so their probabilities are optimistic, not a
held-out estimate. Rule: IARC "After acetic acid" images with `Adequacy:
Adequate`, one image per patient, scored by `app.inference.assess_image`;
the 6 highest-P `high_grade_or_cancer` images and the 6 lowest-P
`negative_or_low_grade` images (`AAEW1`, P=0.282, skipped as leukoplakia
rather than normal). At threshold 0.40 every predicted label matches the
image's annotation (12/12). ROI masks are in `../roi_auto/` (used by the
overlays, not by this model's classification).

| File | Case | Annotation | P(high-grade) | Label @0.40 |
|---|---|---|---|---|
| `AAFQ5.jpg` | iarc_case_159 | high_grade_or_cancer (Type 3 TZ; suspicion of invasive SCC) | 0.852 | high_grade_or_cancer |
| `AABM5.jpg` | iarc_case_118 | high_grade_or_cancer (Type 2 TZ; HSIL) | 0.835 | high_grade_or_cancer |
| `AABY1.jpg` | iarc_case_143 | high_grade_or_cancer (Type 3 TZ; HSIL) | 0.802 | high_grade_or_cancer |
| `AACS6.jpg` | iarc_case_151 | high_grade_or_cancer (Type 3 TZ; suspicion of early invasive SCC) | 0.789 | high_grade_or_cancer |
| `AABS06.jpg` | iarc_case_120 | high_grade_or_cancer (Type 2 TZ; HSIL) | 0.787 | high_grade_or_cancer |
| `AADX2.jpg` | iarc_case_144 | high_grade_or_cancer (Type 3 TZ; HSIL) | 0.760 | high_grade_or_cancer |
| `AAFX3.jpg` | iarc_case_054 | negative_or_low_grade (Type 1 TZ; normal) | 0.259 | negative_or_low_grade |
| `AAAV0.jpg` | iarc_case_070 | negative_or_low_grade (Type 1 TZ; normal, candida) | 0.269 | negative_or_low_grade |
| `AAIS1.jpg` | iarc_case_026 | negative_or_low_grade (Type 3 TZ; normal) | 0.277 | negative_or_low_grade |
| `AAHE.jpg` | iarc_case_014 | negative_or_low_grade (Type 1 TZ; normal) | 0.280 | negative_or_low_grade |
| `AAGB5.jpg` | iarc_case_009 | negative_or_low_grade (Type 1 TZ; normal) | 0.282 | negative_or_low_grade |
| `AAFD1.jpg` | iarc_case_044 | negative_or_low_grade (Type 1 TZ; normal) | 0.288 | negative_or_low_grade |

## Set for the `baseline` model (2026-09-07_1939, threshold 0.38)

Twelve images from the IARC Cervical Cancer Image Bank VIA subset — a
deliberately balanced set, 6 `high_grade_or_cancer` / 6
`negative_or_low_grade`, built from specific IARC case ids requested for
this demo (replacing the previous, differently-curated 15-image set on
2026-09-25). Every image's precomputed SAM ROI mask (required by the frozen
checkpoint — see `ai/vendor/PROVENANCE.md`) is already copied into
`../roi_auto/<stem>.png`. No live segmentation is needed for any of these
twelve.

**Selection rule, same as every prior version of this set:** every image
was run end to end through `app.inference.assess_image` before being added,
confirming the model's prediction matches annotations (at the re-tuned
operating threshold of **0.38** — see
`ai/evaluation/baseline_2026-09-07_1939/threshold_retuning.md`) and the
returned bounding box lands on real cervical tissue, not the corner-artifact
region `ai/vendor/PROVENANCE.md` documents on some images.

Of the 12 case/image ids originally requested, 3 — `AABK1` (case_112),
`AAHQ1` (case_104), `AAEF04` (case_043) — were dropped at this verification
step: the model's own prediction disagreed withsnnotations on each. Each
was replaced with the next same-label, same-quality (`Adequacy: Adequate`)
IARC case the model classifies correctly: `AAEZ3` (case_093) and `AACG1`
(case_094) for the two dropped `high_grade_or_cancer` slots, `AADE0`
(case_002) for the dropped `negative_or_low_grade` slot. A deliberate
"known miss" exhibit for Q&A/limitations purposes remains a separate,
explicitly-labeled thing (as earlier versions of this set used `AAJI2` for)
— not something that should silently sit in the main scripted-demo set.

`AACV03` and `AACV06` are two different images from the *same* patient
(`iarc_case_142`) — kept together on purpose so Examination History can
show a genuine repeat-visit pair for one patient, not only ever one image
per patient.

| File | Case | Annotation | Predicted P(high-grade) | Predicted label @0.38 | Role in the demo |
|---|---|---|---|---|---|
| `AAFQ5.jpg` | iarc_case_159 | high_grade_or_cancer ("Type 3 TZ; suspicion of invasive squamous cell carcinoma") | 0.722 | high_grade_or_cancer | **Strongest positive** in this set — highest probability, most severe Annotation. Shows the Grad-CAM++ overlay at its most confident. |
| `AACV03.jpg` | iarc_case_142 | high_grade_or_cancer ("HSIL on a cervical polyp") | 0.545 | high_grade_or_cancer | **Repeat-visit pair** with `AACV06` — same patient, two distinct exams, for a genuine multi-visit Examination History trace. |
| `AACV06.jpg` | iarc_case_142 | high_grade_or_cancer ("HSIL on a cervical polyp") | 0.512 | high_grade_or_cancer | **Repeat-visit pair** with `AACV03` — same patient, two distinct exams. |
| `AABI3.jpg` | iarc_case_099 | high_grade_or_cancer ("Type 1 TZ; HSIL") | 0.506 | high_grade_or_cancer | **Clear positive.** |
| `AAEZ3.jpg` | iarc_case_093 | high_grade_or_cancer ("Type 2 TZ; HSIL") | 0.462 | high_grade_or_cancer | **Borderline positive** — correctly flagged, but closer to the 0.38 threshold than the other high-grade cases in this set. |
| `AACG1.jpg` | iarc_case_094 | high_grade_or_cancer ("Type 2 TZ; HSIL") | 0.435 | high_grade_or_cancer | **Borderline positive** — same profile as `AAEZ3`; replacement for `AAHQ1` (case_104), which the model misclassified. |
| `AAHL3.jpg` | iarc_case_028 | negative_or_low_grade ("Type 2 TZ; normal") | 0.270 | negative_or_low_grade | **Strongest negative** in this set — lowest probability, unambiguous normal colposcopy. |
| `AAIY2.jpg` | iarc_case_197 | negative_or_low_grade ("Recurrence after LLETZ") | 0.334 | negative_or_low_grade | **Clear negative** — post-treatment follow-up case, still correctly read as no current high-grade pattern. |
| `AAJB2.jpg` | iarc_case_088 | negative_or_low_grade ("Type 1 TZ; LSIL") | 0.328 | negative_or_low_grade | **Clear negative** — Annotation is LSIL (a low-grade lesion), a slightly less clean "normal" than the others but still correctly classified. |
| `AAIL3.jpg` | iarc_case_017 | negative_or_low_grade ("Type 1 TZ; normal") | 0.326 | negative_or_low_grade | **Clear negative.** |
| `AAGF1.jpg` | iarc_case_012 | negative_or_low_grade ("Type 1 TZ; normal") | 0.325 | negative_or_low_grade | **Clear negative.** |
| `AADE0.jpg` | iarc_case_002 | negative_or_low_grade ("Type 1 TZ; normal") | 0.323 | negative_or_low_grade | **Clear negative** — replacement for `AAEF04` (case_043), which the model misclassified. |

**Do not add more images to this folder without updating this table and
generating their ROI mask first** (copy from
`Desktop/RESNET+GRADCAM/outputs/roi_auto/<stem>.png` if the image is already
part of the IARC dataset, or run `python cervix_train.py roi-sam` on it
first if not — see the constraint documented in `ai/vendor/PROVENANCE.md`).
