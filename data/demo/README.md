# Frozen demo image sets

The demo set follows the active model (`CERVIX_MODEL` in `app/paths.py`):
the `best` model (default) uses the set below; the `baseline` model uses the
original set further down, unchanged. Both sets stay on disk and both are
served by the API, so exams recorded with either set keep their images in
Examination History after a switch.

## Set for the `best` model (2026-09-27_2242, threshold 0.40, no ROI crop)

**For evaluation, chosen for correct results and XAI agreement:** all 12
come from that model's **training** patients, so their probabilities are
optimistic, not a held-out estimate. Candidates: IARC "After acetic acid"
images with `Adequacy: Adequate`, one per patient, correct at 0.40 with
margin (high-grade P >= 0.55, normal P <= 0.33): 39 high-grade and 27
normal. Each was run through `cervix_xai.explain_image` (as in the XAI
panel), and the 6 per class with the best agreement were kept: mean and
minimum Dice between Grad-CAM++, Grad-CAM and Eigen-CAM, minus the share of
CAM outside the ROI (plus, for high-grade, the share of the consensus map
on CIELAB acetowhite epithelium). Every predicted label matches the
annotation (12/12). `AAGF1` is also in the baseline set.

ROI: since 2026-11-28 this set uses the hand-drawn cervix masks in
`../roi_manual/` (from `RESNET+GRADCAM/outputs/roi_manual`). The model does
not read the ROI to classify (trained without ROI crop), so P and labels are
unchanged; the Dice and out-of-ROI columns below are re-measured with those
masks (mean out-of-ROI 0.17 with the SAM masks, 0.15 with the drawn ones).
Since 2026-11-28 the XAI panel also runs HiResCAM (before Eigen-CAM); it is
class-specific, so it joins the consensus regions and MERGE panels, and the
Dice column is the mean over the 6 pairs of the 4 CAM methods (mean out-of-ROI
with HiResCAM: 0.14).

| File | Case | Annotation | P(high-grade) | XAI Dice (mean of 6 pairs, 4 CAMs) | CAM outside ROI |
|---|---|---|---|---|---|
| `AABY1.jpg` | iarc_case_143 | high_grade_or_cancer (Type 3 TZ; HSIL) | 0.802 | 0.89 | 0.12 |
| `AABU6.jpg` | iarc_case_107 | high_grade_or_cancer (Type 1 TZ; HSIL, congenital TZ) | 0.556 | 0.73 | 0.02 |
| `AABV3.jpg` | iarc_case_110 | high_grade_or_cancer (Type 1 TZ; HSIL) | 0.589 | 0.61 | 0.27 |
| `AADW3.jpg` | iarc_case_153 | high_grade_or_cancer (Type 3 TZ; suspicion of SCC) | 0.684 | 0.52 | 0.07 |
| `AAHU6.jpg` | iarc_case_138 | high_grade_or_cancer (Type 3 TZ; HSIL) | 0.599 | 0.52 | 0.06 |
| `AACX3.jpg` | iarc_case_196 | high_grade_or_cancer (HSIL recurrence after LLETZ) | 0.701 | 0.62 | 0.05 |
| `AAIR2.jpg` | iarc_case_023 | negative_or_low_grade (Type 1 TZ; normal) | 0.314 | 0.87 | 0.05 |
| `AAAV0.jpg` | iarc_case_070 | negative_or_low_grade (Type 1 TZ; normal, candida) | 0.269 | 0.92 | 0.28 |
| `AAAT3.jpg` | iarc_case_068 | negative_or_low_grade (Type 1 TZ; normal, candida) | 0.322 | 0.70 | 0.10 |
| `AAGB5.jpg` | iarc_case_009 | negative_or_low_grade (Type 1 TZ; normal) | 0.282 | 0.70 | 0.12 |
| `AAFL2.jpg` | iarc_case_048 | negative_or_low_grade (Type 1 TZ; normal) | 0.289 | 0.83 | 0.26 |
| `AAGF1.jpg` | iarc_case_012 | negative_or_low_grade (Type 1 TZ; normal) | 0.303 | 0.72 | 0.30 |

## Set for the `baseline` model (2026-09-07_1939, threshold 0.38)

> **Not in the repository.** Only the 12 images of the `best` set above (and
> their masks in `../roi_manual/`) are tracked in git. The baseline images below
> and their SAM masks (`../roi_auto/`) stay on the authors' machines; to use
> `CERVIX_MODEL=baseline` from a fresh clone, copy them from the IARC image
> bank and generate the masks as described at the end of this file.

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
| `AAGF1.jpg` | iarc_case_012 | negative_or_low_grade ("Type 1 TZ; normal") | 0.325 | 0.72 | 0.30 |
| `AADE0.jpg` | iarc_case_002 | negative_or_low_grade ("Type 1 TZ; normal") | 0.323 | negative_or_low_grade | **Clear negative** — replacement for `AAEF04` (case_043), which the model misclassified. |

**Do not add more images to this folder without updating this table and
generating their ROI mask first** (copy from
`Desktop/RESNET+GRADCAM/outputs/roi_auto/<stem>.png` if the image is already
part of the IARC dataset, or run `python cervix_train.py roi-sam` on it
first if not — see the constraint documented in `ai/vendor/PROVENANCE.md`).
