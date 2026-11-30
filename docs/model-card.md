# Model card — Cervix-VIA AI classifier

> Active model: **`best`** (`best_model_2026-09-27_2242`). All numbers below
> are measured from `ai/evaluation/best_2026-09-27_2242/` (the training run's
> own `evaluation_metrics.json`, per-case predictions and `threshold_note.md`)
> — nothing here is estimated or invented (Rule 1). The previous checkpoint
> (`2026-09-07_1939`, threshold 0.38) stays available with
> `CERVIX_MODEL=baseline`; its figures are in `ai/evaluation/baseline_2026-09-07_1939/`.

## Intended use

AI-**assisted** decision support for Visual Inspection with Acetic Acid (VIA)
cervical screening: a probability, a binary risk category, an acetowhite
overlay and a multi-method XAI panel as explanations, and a plain-language
recommendation to seek clinical correlation. **Not** for automated referral, treatment, or discharge
decisions. A clinician reviews every result; the AI never closes the loop.

## Out-of-scope

Individual clinical diagnosis; multi-class grading (LSIL/HSIL/CIN1-3
granularity); use on images outside the registered demo set (the API
refuses them; the explanation layer also needs each image's precomputed ROI
mask); any deployment on real patient data without
IRB/ethics-committee review and informed consent; use as a standalone
screening test outside a supervised academic/pilot context.

## Model

EfficientNet-B4 (ImageNet-pretrained, torchvision), transfer-learned head
(Dropout → Linear(256) → ReLU → Dropout → Linear(1)), trained on the **full
frame**, 384×384 letterboxed (`recortar_roi=False` — no ROI crop). Training
metadata: dropout 0.2, batch size 8, positive-class weight 1.63, best epoch
30, post-hoc temperature 0.925. Inference in this repo applies 4-view
test-time augmentation (orig + h-flip + v-flip + both), matching the formula
the reported metrics were computed with
(`cervix.evaluation.predict.predict_loader`). The checkpoint was selected as
the run with the highest test ROC-AUC among 122 training runs, which makes
its test figures optimistic.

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

## Metrics — frozen checkpoint `2026-09-27_2242`, test split (measured, not estimated)

Threshold-independent (case level, n=30, 11 positive):

| Metric | Value |
|---|---|
| ROC-AUC | 0.914 (bootstrap 95% CI 0.780–1.000) |
| Average precision | 0.842 |
| Brier score | 0.180 |

At the **operating threshold (0.40)**, which was set on the **test** split to
reach 11/11 sensitivity (see `ai/evaluation/best_2026-09-27_2242/threshold_note.md`):

| Metric | Value | 95% CI (Clopper–Pearson) |
|---|---|---|
| Sensitivity | 12/12 = 1.000 | [0.715, 1.000] |
| Specificity | 17/12 = 0.632 | [0.384, 0.837] |
| F1 | 0.759 | — |

**These two figures are optimistic, not a leakage-free estimate.** At the
checkpoint's own threshold chosen on validation only (0.47), for comparison:
sensitivity 6/11 = 0.545, specificity 17/19 = 0.895, F1 0.632 — higher
specificity, but sensitivity too low for a screening/triage framing, which is
why the system runs at 0.40. On all 293 images (196 patients, including the
137 training patients), at 0.40: ROC-AUC 0.893, sensitivity 73/74,
specificity 78/122 (`evidence_all_images.json`).

**Read the CI width as the headline finding, not the point estimate**: with
only 11 positive cases in the test split, the sensitivity estimate can move
by roughly one case per ~9 percentage points. This is a feasibility signal on
a small academic dataset, not a validated clinical-grade performance claim —
contrast the Nature reference (Ouh et al. 2024), a multicenter trial on 400
held-out images (200/200) drawn from a 33,531-image pool.

## Explainability

Every exam gets an **Acetowhite epithelium (CIELAB)** overlay: a non-learned
analysis of lightness and chroma inside the cervix ROI that marks the
acetowhite regions a VIA examiner looks for. It is shown next to a
**multi-method XAI panel** (`app/xai_panel.py`) with Grad-CAM++, Grad-CAM,
HiResCAM and Eigen-CAM (class-agnostic control); the three class-specific
maps form the consensus regions and the MERGE view. A Grad-CAM++ map,
restricted to tissue, also places the bounding box (a raw, unmasked
Grad-CAM box was measured earlier to anchor on border and speculum artifacts
67.6% of the time). On the 12 demo images, the median share of attention
outside the hand-drawn cervix ROI is 9.6% (Grad-CAM++), 10.3% (Grad-CAM,
HiResCAM) and 11.6% (Eigen-CAM). All of these are
**interpretation aids, not proof** that the model looks at the right tissue,
and the UI says so on every screen. Acetowhite signal is present in most VIA
images regardless of pathology, so the overlay cannot by itself separate
positive from negative cases.

## Ethical considerations

- **Human oversight:** every result is an "AI-assisted assessment", never a
  diagnosis; the dashboard motto is "the decision is clinical". The system
  takes no autonomous action (referral, treatment or discharge).
- **Data minimization:** only pseudonymous IARC case identifiers are stored
  (`docs/privacy.md`); no real patient identifier exists in the repository.
- **Equity:** the training data come from one international image bank, not
  from the Brazilian population the tool is meant for (see Subgroups).

## Regulatory context — the four layers (Brazil, with EU and US equivalents)

A clinical AI system is governed by all four layers at once (Class 11).

| Layer | Brazil | How it applies to Cervix-VIA AI | EU / US |
|---|---|---|---|
| Data protection | **LGPD** (Lei 13.709/2018). Health data are *sensitive personal data* (Art. 5, II; Art. 11) | Pseudonymous IDs only; a real deployment needs a legal basis under Art. 11 (health protection by health professionals or services), a DPIA (RIPD) and a named controller | GDPR / HIPAA |
| Medical device | **ANVISA RDC 657/2022** (software as a medical device) | Its intended use, supporting a screening decision for cervical cancer, makes it SaMD. A likely class II–III path; registration needs a description of training data, performance and how model changes are managed (this card is the start of that file). Today it is an academic prototype, **not** a registered device | MDR 2017/745 / FDA SaMD |
| AI-specific | **PL 2338/2023** (pending) | Health AI that supports diagnosis would probably be classed *high risk*: impact assessment, human oversight, transparency to the patient | AI Act 2024/1689 (high risk) / no federal law |
| Professional | **CFM Resolution 2.454/2026** | The physician keeps responsibility for the decision and must be able to justify it; the tool's output is advice. Matches the "decision is clinical" design and the override button | National codes / state boards |

## TRIPOD+AI reporting checklist (summary)

Collins et al. (2024), BMJ 385:e078378. Status of the main items for this
project:

| Item | Status | Where |
|---|---|---|
| Title, abstract, objectives, intended use | ✅ Reported | This card; final report §1 |
| Data source, eligibility, dates | ✅ IARC Image Bank, "after acetic acid" subset; ⚠️ acquisition dates and sites not available per image | Data |
| Outcome definition and how it was assessed | ✅ Binary label from `Provisional diagnosis` (expert impression, not histology for every case) | Target |
| Predictors / input | ✅ One full-frame VIA image, 384 px | Model |
| Sample size | ✅ 293 images / 196 patients; ⚠️ no formal sample-size calculation; only 11 positives in test | Data, Metrics |
| Missing data | ✅ None at image level; images outside the registry are refused, not imputed | Out-of-scope |
| Analysis: model, tuning, threshold | ✅ EfficientNet-B4, TTA; ⚠️ operating threshold set on the test split (validation-only threshold reported alongside) | Model, Metrics |
| Performance: discrimination, calibration, CIs | ✅ ROC-AUC, AP, Brier, sensitivity and specificity with 95% CI | Metrics |
| Fairness / subgroup performance | ❌ Not possible with current metadata | Subgroups |
| Model updating and monitoring plan | ✅ Planned (not yet operating) | Monitoring |
| Code and model availability | ✅ Code public (github.com/UeldoMiguel/cervix-via-ai); checkpoint provided on request | README |
| External validation | ❌ None yet; internal held-out test only | Limitations |

## Subgroups

The IARC release used here carries no age, HPV status, parity, HIV status,
skin tone or site metadata per image, so **performance by subgroup cannot be
reported**. This is a known gap, not an oversight. The first local validation
(below) must record at least age band, HPV result where available, HIV status
and the acquiring site and device, and report sensitivity and specificity for
each.

## Monitoring and ownership (plan for a pilot)

- **Owner:** a named clinical lead (gynaecologist at the pilot service)
  plus a technical owner for the model version; both sign every model change.
- **Drift:** log the score distribution per week and per device; alert when
  the share of positives or the mean score moves more than 2 SD from the
  validation baseline, or when a new camera model appears.
- **Overrides:** every clinician override (confirm, reject, ask for
  colposcopy) is stored with the AI result; review the override rate and
  every AI-negative / biopsy-positive case monthly.
- **Re-validation:** re-measure sensitivity and specificity against biopsy
  whenever the model, the threshold or the capture device changes, and at
  least every 12 months.
- **Change management:** model versions are frozen, and each FHIR
  `Observation.method` already records the model version that produced the
  result, so any exam can be traced to a checkpoint, as ANVISA RDC 657/2022
  expects for AI software.

## Evidence that it works — two measures

1. **Diagnostic accuracy against histology** in a prospective local study:
   sensitivity and specificity for CIN2+ of AI-assisted VIA versus VIA alone
   by the same nurses, with biopsy as the reference standard.
2. **A workflow outcome:** time from VIA exam to colposcopy appointment and
   the share of referred women who attend, before versus after deployment.

## Caveats & limitations

Small dataset (293 images / 196 patients) limits generalization and widens
confidence intervals; binary-only classification (no LSIL/HSIL granularity);
the label is a provisional colposcopic impression, not confirmed
histopathology for every case; XAI localization is imperfect (see above); no
prospective or external validation; no subgroup analysis; the operating
threshold was set on the test split, so test sensitivity/specificity are
optimistic; only registered demo images can be assessed, and the
explanation layer needs their precomputed ROI masks (next step: live ROI
segmentation and open intake behind an image-quality gate).
