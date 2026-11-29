"""The frozen demo image set, as data — single source of truth for the API.

Mirrors the table in data/demo/README.md exactly. If that table changes,
update this dict to match (and vice versa) — they must not drift apart.

This is what makes `POST /predict` safe for the MVP: the checkpoint needs a
precomputed ROI mask (see ai/vendor/PROVENANCE.md), which only these images
have in this repo. Accepting an arbitrary upload here would silently run the
model off-distribution — see app/inference/service.py's own docstring. A
future, non-MVP version that adds live SAM segmentation would replace this
registry with a real upload path (project plan §24, P3).

Replaced 2026-09-25: the previous 15-image set (a mix of "clear" cases and a
batch chosen for cross-method XAI agreement) was swapped for a deliberately
balanced 12-image set — 6 high_grade_or_cancer, 6 negative_or_low_grade —
built from specific IARC case ids requested for this demo. AACV06 and
AACV03 are two images from the *same* patient (iarc_case_142), kept
together on purpose so Examination History can show a real repeat-visit
pair rather than only ever one image per patient.

All 12 were verified the same way every prior image in this registry was:
by actually running `app.inference.assess_image` end to end and confirming
the model's prediction matches ground truth, the ROI crop applied, and the
returned bounding box lands on real cervical tissue rather than the
corner-artifact region PROVENANCE.md documents on some images. Of the 12
originally requested ids, 3 (AABK1/case_112, AAHQ1/case_104, AAEF04/
case_043) were dropped at this stage — the model disagreed with ground
truth on each — and replaced with the next same-label, same-quality
("Adequate") IARC case the model gets right: AAEZ3 (case_093) and AACG1
(case_094) for the two dropped high_grade_or_cancer slots, AADE0 (case_002)
for the dropped negative_or_low_grade slot. This keeps every scripted demo
run showing a correct classification, consistent with how every image here
has been curated since the original 4 — a deliberate "known miss" exhibit
for Q&A/limitations purposes is a separate, explicitly-labeled thing (see
project history), not something that should silently sit in the main set.
"""

from __future__ import annotations

from dataclasses import dataclass

from .paths import ACTIVE_MODEL, DEMO_IMAGE_DIR


@dataclass(frozen=True)
class DemoImage:
    image_id: str  # matches the file stem, e.g. "AAFQ5"
    case_id: str
    ground_truth_label: str
    role: str  # human-readable role in the demo, from data/demo/README.md

    @property
    def path(self):
        return DEMO_IMAGE_DIR / f"{self.image_id}.jpg"


#: Demo set used with the `baseline` model (2026-09-07_1939, threshold 0.38).
BASELINE_DEMO_IMAGES: dict[str, DemoImage] = {
    d.image_id: d
    for d in [
        # -- high_grade_or_cancer (6) --
        DemoImage("AAFQ5", "iarc_case_159", "high_grade_or_cancer", "Strongest positive (P=0.72)"),
        DemoImage("AACV03", "iarc_case_142", "high_grade_or_cancer", "Repeat-visit pair with AACV06 (same patient)"),
        DemoImage("AACV06", "iarc_case_142", "high_grade_or_cancer", "Repeat-visit pair with AACV03 (same patient)"),
        DemoImage("AABI3", "iarc_case_099", "high_grade_or_cancer", "Clear positive"),
        DemoImage("AAEZ3", "iarc_case_093", "high_grade_or_cancer", "Borderline positive (correctly flagged, low margin)"),
        DemoImage("AACG1", "iarc_case_094", "high_grade_or_cancer", "Borderline positive (correctly flagged, low margin)"),
        # -- negative_or_low_grade (6) --
        DemoImage("AAHL3", "iarc_case_028", "negative_or_low_grade", "Strongest negative (P=0.27)"),
        DemoImage("AAIY2", "iarc_case_197", "negative_or_low_grade", "Clear negative"),
        DemoImage("AAJB2", "iarc_case_088", "negative_or_low_grade", "Clear negative"),
        DemoImage("AAIL3", "iarc_case_017", "negative_or_low_grade", "Clear negative"),
        DemoImage("AAGF1", "iarc_case_012", "negative_or_low_grade", "Clear negative"),
        DemoImage("AADE0", "iarc_case_002", "negative_or_low_grade", "Clear negative"),
    ]
}

#: Demo set used with the `best` model (2026-09-27_2242, threshold 0.40).
#: For evaluation: all 12 come from that model's TRAINING patients, so their
#: probabilities are optimistic, not a held-out estimate. Rule: Adequacy
#: "Adequate", one image per patient, correct at 0.40 with margin (high-grade
#: P >= 0.55, normal P <= 0.33); among those 66 candidates, the 6 per class
#: with the best XAI agreement: mean and minimum Dice between Grad-CAM++,
#: Grad-CAM and Eigen-CAM, minus out-of-ROI leakage (plus, for high-grade,
#: the share of the consensus map on CIELAB acetowhite epithelium).
#: P values below are from app.inference.assess_image (no ROI crop, 4-view
#: TTA); "XAI Dice" is the mean pairwise Dice of the four CAM methods
#: (Grad-CAM++, Grad-CAM, HiResCAM, Eigen-CAM),
#: measured with the hand-drawn ROI masks (data/roi_manual).
BEST_DEMO_IMAGES: dict[str, DemoImage] = {
    d.image_id: d
    for d in [
        # -- high_grade_or_cancer (6) --
        DemoImage("AABY1", "iarc_case_143", "high_grade_or_cancer", "Best XAI agreement, HSIL (P=0.80, XAI Dice 0.89)"),
        DemoImage("AABU6", "iarc_case_107", "high_grade_or_cancer", "HSIL, lowest CAM leakage (P=0.56, XAI Dice 0.73)"),
        DemoImage("AABV3", "iarc_case_110", "high_grade_or_cancer", "HSIL, CAM on acetowhite (P=0.59, XAI Dice 0.61)"),
        DemoImage("AADW3", "iarc_case_153", "high_grade_or_cancer", "Suspected carcinoma (P=0.68, XAI Dice 0.52)"),
        DemoImage("AAHU6", "iarc_case_138", "high_grade_or_cancer", "HSIL (P=0.60, XAI Dice 0.52)"),
        DemoImage("AACX3", "iarc_case_196", "high_grade_or_cancer", "HSIL recurrence after LLETZ (P=0.70, XAI Dice 0.62)"),
        # -- negative_or_low_grade (6) --
        DemoImage("AAIR2", "iarc_case_023", "negative_or_low_grade", "Best XAI agreement, normal (P=0.31, XAI Dice 0.87)"),
        DemoImage("AAAV0", "iarc_case_070", "negative_or_low_grade", "Normal with candida (P=0.27, XAI Dice 0.92)"),
        DemoImage("AAAT3", "iarc_case_068", "negative_or_low_grade", "Normal with candida (P=0.32, XAI Dice 0.70)"),
        DemoImage("AAGB5", "iarc_case_009", "negative_or_low_grade", "Normal (P=0.28, XAI Dice 0.70)"),
        DemoImage("AAFL2", "iarc_case_048", "negative_or_low_grade", "Normal (P=0.29, XAI Dice 0.83)"),
        DemoImage("AAGF1", "iarc_case_012", "negative_or_low_grade", "Normal (P=0.30, XAI Dice 0.72)"),
    ]
}

#: The selectable demo set follows the active model (CERVIX_MODEL, app/paths.py).
DEMO_IMAGES: dict[str, DemoImage] = BEST_DEMO_IMAGES if ACTIVE_MODEL == "best" else BASELINE_DEMO_IMAGES

# Lookup covers BOTH sets, so exams recorded with the other set still show
# their image, overlay and DICOM in Examination History after a switch.
_ALL_DEMO_IMAGES: dict[str, DemoImage] = {**BASELINE_DEMO_IMAGES, **BEST_DEMO_IMAGES}


def get_demo_image(image_id: str) -> DemoImage | None:
    return _ALL_DEMO_IMAGES.get(image_id)
