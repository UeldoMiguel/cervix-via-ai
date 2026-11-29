# System evaluation — three tiers (project plan §19)

Active model: **`best`** (`best_model_2026-09-27_2242`, EfficientNet-B4,
full frame, operating threshold 0.40). Levels 2 and 3 were measured by
`tests/evaluate_system.py` against a live local instance on 2026-11-29; raw
output: `outputs/evaluation_report.json` (regenerate any time with the API
running: `python tests/evaluate_system.py`). Every number below is measured,
not estimated — see the script and `ai/evaluation/best_2026-09-27_2242/`.

## Level 1 — Machine Learning

Quoted from `ai/evaluation/best_2026-09-27_2242/evaluation_metrics.json` and
its per-case test predictions (not re-trained or re-split by this script).
Full detail: `docs/model-card.md` and
`ai/evaluation/best_2026-09-27_2242/threshold_note.md`.

| Metric | Value | Split |
|---|---|---|
| ROC-AUC | 0.914 (bootstrap 95% CI 0.780–1.000) | test, case level, n=30 |
| Average precision | 0.842 | test, case level, n=30 |
| Brier score | 0.180 | test, case level, n=30 |
| Sensitivity (at operating threshold 0.40) | 11/11 = 1.000 (95% CI 0.715–1.000) | test, case level |
| Specificity (at operating threshold 0.40) | 12/19 = 0.632 (95% CI 0.384–0.837) | test, case level |
| Sensitivity / specificity at the validation-only threshold 0.47 | 6/11 = 0.545 / 17/19 = 0.895 | test, case level |
| All 293 images (196 patients, incl. training), at 0.40 | ROC-AUC 0.893; sensitivity 73/74; specificity 78/122 | `evidence_all_images.json` |

**Caveat:** 0.40 was set on the test split to reach 11/11 sensitivity, so
the two test figures at 0.40 are optimistic; the leakage-free test figures
are the 0.47 row. The checkpoint was also selected as the highest-test-AUC
run of 122, which adds selection optimism to the test AUC.

## Level 2 — Software / API

12 `POST /predict` calls (3 repetitions × 4 demo images: AABY1, AABV3,
AAIR2, AAAV0) against a warm (post-startup) local instance, GPU inference:

| Metric | Value |
|---|---|
| Health check | OK |
| Mean latency | 0.385 s |
| Median latency | 0.367 s |
| Min / Max latency | 0.341 s / 0.594 s |
| Std. dev | 0.068 s |
| Both labels observed across the demo set | yes |
| Unknown `image_id` → | `422` |
| Unknown `exam_id` → | `404` |
| Unknown `patient_id` (FHIR) → | `404` |
| FHIR generation success rate | 12/12 (100%) |

Latency is end-to-end from the client's perspective (HTTP round trip
including full-frame preprocessing, 4-view TTA classification, the
acetowhite overlay and the tissue bounding box, and the SQLite write) — not
just model forward-pass time. All three documented error paths respond with
the correct, informative status code rather than a generic 500 or a silent
wrong answer.

## Level 3 — Healthcare workflow

| Check | Result |
|---|---|
| A dashboard result traces back to its exam, device, and FHIR resource ids | ✅ yes |
| An explanation (acetowhite overlay; multi-method XAI panel on demand) is available for every completed exam | ✅ yes |
| Non-diagnostic ("AI-assisted assessment") framing is consistent across the API response and the FHIR `DiagnosticReport.conclusion` | ✅ yes |

Baseline (`CERVIX_MODEL=baseline`, `2026-09-07_1939`, threshold 0.38):
ROC-AUC 0.861, sensitivity 0.909, specificity 0.579 on the same test split —
see `ai/evaluation/baseline_2026-09-07_1939/`.
