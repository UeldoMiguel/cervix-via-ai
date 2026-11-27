# Threshold re-tuning - frozen baseline `2026-09-07_1939`

**Method:** reused `cervix.limiar` as-is (already implemented in the vendored
package, with its own documented rationale for exactly this problem - see
`ai/vendor/cervix/limiar.py`). Threshold selected on the **validation split
only** (29 cases, 11 positive), then applied unmodified to the **held-out test
split** (30 cases, 11 positive) for an honest, leakage-free readout. Script:
scratchpad `tune_threshold.py` (see run log below), not checked into the repo
since it is a one-off analysis, not a reusable module.

## Candidates compared

| Criterion | Threshold (from val) | Test sensitivity | Test specificity | Test F1 |
|---|---|---|---|---|
| Youden's J | 0.44 | 0.545 (95% CI 0.234–0.833) | 0.947 | 0.667 |
| **`spec_sens`, sens_min=0.90 (project default)** | **0.38** | **0.909 (95% CI 0.587–0.998)** | **0.579 (95% CI 0.335–0.797)** | **0.690** |
| `spec_sens`, sens_min=0.95 | 0.38 (same boundary) | 0.909 | 0.579 | 0.690 |
| Checkpoint's saved threshold (provisional, single-split) | 0.44 | 0.545 | 0.947 | 0.667 |

## Decision

**Adopt threshold = 0.38**, via the `spec_sens` criterion with
`sens_minima=0.90` - the same default the source project already uses
elsewhere, chosen for the same documented reason (Youden weighs sensitivity
and specificity equally, which on a screening problem quietly sacrifices the
one that matters most; F1 doesn't count true negatives, which is what
actually drives unnecessary-colposcopy referrals).

This changes the demo's operating point from **54.5% sensitivity / 94.7%
specificity** (checkpoint default) to **90.9% sensitivity / 57.9%
specificity**. That is the correct trade-off for a *screening/triage*
framing (Rule: prioritize sensitivity; brief explicitly asks to sweep
thresholds rather than default to whatever maximizes accuracy) - at the cost
of roughly 4 in 10 true negatives being flagged for confirmatory review, which
is the expected and acceptable price of a high-sensitivity screening test, not
a flaw to hide.

**Limitation to state plainly in the report, not omit:** with only 11
positive cases in the test split, the sensitivity estimate carries a wide
95% CI (0.587–0.998) - one or two cases would move it substantially. This
number is a defensible operating point, not a precise clinical performance
claim (consistent with §18 of the project plan).

## Where this threshold must be used

`app/inference/` must call `cervix.inference.predict_image` (or the
lower-level model call) with **threshold=0.38 explicitly**, overriding the
checkpoint's own saved `ckpt["threshold"]` (0.44) at the API layer - do not
silently trust the checkpoint's default. Document this override next to
wherever the checkpoint is loaded, so it survives a future checkpoint swap
without becoming a silent regression.
