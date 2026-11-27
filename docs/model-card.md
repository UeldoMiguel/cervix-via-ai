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

Every exam gets an **Acetowhite epithelium (CIELAB)** overlay: a non-learned
analysis of lightness and chroma inside the cervix ROI that marks the
acetowhite regions a VIA examiner looks for. It is shown next to a
**multi-method XAI panel** (`app/xai_panel.py`) with Grad-CAM++, Grad-CAM,
Eigen-CAM (as a control) and their consensus; a Grad-CAM++ map also places
the bounding box. The raw, unmasked Grad-CAM approach was measured by this
codebase to anchor on border and speculum artifacts 67.6% of the time on the
test split, which is why maps are masked by the tissue ROI. All of these are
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
| Predictors / input | ✅ One ROI-cropped VIA image, 384 px | Model |
| Sample size | ✅ 293 images / 196 patients; ⚠️ no formal sample-size calculation; only 11 positives in test | Data, Metrics |
| Missing data | ✅ None at image level; images without ROI mask are refused, not imputed | Out-of-scope |
| Analysis: model, tuning, threshold | ✅ EfficientNet-B4, val-only threshold re-tuning, TTA | Model, Metrics |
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
prospective or external validation; no subgroup analysis; the frozen
checkpoint needs a precomputed ROI mask, so it cannot yet classify a
genuinely new image end to end (next step: live SAM segmentation).
