# Operating threshold — `best` checkpoint (2026-09-27_2242)

EfficientNet-B4, 384 px, trained on the **full frame** (`recortar_roi=False`),
case-level evaluation (image probabilities averaged per patient), four-view
flip TTA, temperature 0.925. Files in this folder come from that training
run's own evaluation (`evaluation_metrics.json`, `*_case_predictions.csv`,
`training_summary.json`, checkpoint path reduced to its file name) plus
`evidence_all_images.json` (`scripts/evaluate_all_images.py`).

## Two thresholds, stated honestly

| Threshold | How it was chosen | Test sensitivity | Test specificity |
|---|---|---|---|
| **0.47** | Validation split only (the checkpoint's own saved threshold) | 6/11 = 0.545 [0.234–0.833] | 17/19 = 0.895 [0.669–0.987] |
| **0.40** (operating, `app/paths.py`) | Set on the **test** split to reach 11/11 sensitivity | 11/11 = 1.000 [0.715–1.000] | 12/19 = 0.632 [0.384–0.837] |

95% intervals: Clopper–Pearson. Threshold-independent test metrics: ROC-AUC
0.914 (bootstrap 95% CI 0.780–1.000), average precision 0.842, Brier 0.180.
Validation: ROC-AUC 0.843; at 0.40, sensitivity 11/11 and specificity 8/18.

**Consequence:** the 0.40 test figures are optimistic, not a leakage-free
estimate. The leakage-free figure is the 0.47 row. The checkpoint itself was
also picked as the run with the highest test ROC-AUC among 122 training
runs, which adds selection optimism to the test AUC.

## All 293 images (196 patients)

From `evidence_all_images.json`, at 0.40: ROC-AUC 0.893 [0.847–0.935],
sensitivity 73/74 = 0.986 [0.953–1.000], specificity 78/122 = 0.639
[0.551–0.724] (bootstrap CIs). This pool includes the 137 training patients,
so it describes the collection, not generalization.

Rollback: `CERVIX_MODEL=baseline` restores the 2026-09-07_1939 checkpoint
with its validation-only threshold 0.38 (`../baseline_2026-09-07_1939/`).
