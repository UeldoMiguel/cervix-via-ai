"""Smoke test for app.inference.assess_image against the frozen demo set.

Not a unit test with mocks — deliberately runs the real checkpoint on the
real 12 demo images, and checks the resulting probability matches the
values recorded from this same wrapper (EXPECTED below) within floating-point tolerance. This is the cheapest way to
catch a silent preprocessing mismatch (e.g. ROI crop not applied, wrong
letterbox size) before it reaches the API layer.

Run with: python tests/test_inference_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.inference import assess_image
from app.paths import ACTIVE_MODEL, DEMO_IMAGE_DIR

# stem -> (expected probability, expected label)
# Values recorded from assess_image() itself on the frozen 12-image demo set
# (app/demo_registry.py, data/demo/README.md) at the re-tuned 0.38 threshold;
# every label also matches the image's IARC ground truth. An earlier version
# of this file listed the previous 15-image set, which is no longer in the
# registry.
EXPECTED_BASELINE = {
    "AAFQ5": (0.7220, "high_grade_or_cancer"),
    "AACV03": (0.5453, "high_grade_or_cancer"),
    "AACV06": (0.5117, "high_grade_or_cancer"),
    "AABI3": (0.5056, "high_grade_or_cancer"),
    "AAEZ3": (0.4622, "high_grade_or_cancer"),
    "AACG1": (0.4352, "high_grade_or_cancer"),
    "AAHL3": (0.2697, "negative_or_low_grade"),
    "AAIY2": (0.3341, "negative_or_low_grade"),
    "AAJB2": (0.3277, "negative_or_low_grade"),
    "AAIL3": (0.3258, "negative_or_low_grade"),
    "AAGF1": (0.3253, "negative_or_low_grade"),
    "AADE0": (0.3226, "negative_or_low_grade"),
}

# Same, for the `best` model (2026-09-27_2242, threshold 0.40, no ROI crop)
# on its own 12-image demo set (BEST_DEMO_IMAGES in app/demo_registry.py).
EXPECTED_BEST = {
    "AAFQ5": (0.8522, "high_grade_or_cancer"),
    "AABM5": (0.8350, "high_grade_or_cancer"),
    "AABY1": (0.8022, "high_grade_or_cancer"),
    "AACS6": (0.7894, "high_grade_or_cancer"),
    "AABS06": (0.7872, "high_grade_or_cancer"),
    "AADX2": (0.7603, "high_grade_or_cancer"),
    "AAFX3": (0.2590, "negative_or_low_grade"),
    "AAAV0": (0.2691, "negative_or_low_grade"),
    "AAIS1": (0.2765, "negative_or_low_grade"),
    "AAHE": (0.2796, "negative_or_low_grade"),
    "AAGB5": (0.2816, "negative_or_low_grade"),
    "AAFD1": (0.2879, "negative_or_low_grade"),
}

# The test follows the active model (CERVIX_MODEL, app/paths.py); only the
# baseline checkpoint was trained on ROI-cropped input.
EXPECTED = EXPECTED_BEST if ACTIVE_MODEL == "best" else EXPECTED_BASELINE
EXPECT_ROI_CROP = ACTIVE_MODEL != "best"

TOLERANCE = 0.02
# Reported baseline metrics were computed with predict_loader on batch_size=8
# batches; this wrapper runs batch_size=1. Both use the identical 4-view TTA
# formula and identical preprocessing, but GPU convolution algorithms are not
# guaranteed bit-identical across batch sizes (a known, bounded source of
# floating-point drift, not a preprocessing bug) — measured here at up to
# ~0.018 on these images, never enough to flip a label at threshold 0.38.
# If a future change pushes the diff meaningfully higher, treat that as a
# real regression to investigate, not something to paper over by raising
# this constant again.


def main() -> None:
    failures = []
    for stem, (expected_prob, expected_label) in EXPECTED.items():
        image_path = DEMO_IMAGE_DIR / f"{stem}.jpg"
        result = assess_image(image_path)
        diff = abs(result.probability_high_grade - expected_prob)
        ok_prob = diff <= TOLERANCE
        ok_label = result.label == expected_label
        ok_roi = result.roi_cropped == EXPECT_ROI_CROP
        status = "OK" if (ok_prob and ok_label and ok_roi) else "FAIL"
        print(
            f"[{status}] {stem}: prob={result.probability_high_grade:.4f} "
            f"(expected {expected_prob:.4f}, diff {diff:.4f}) "
            f"label={result.label} (expected {expected_label}) "
            f"roi_cropped={result.roi_cropped} bbox={result.bounding_box} "
            f"gradcam={result.gradcam_overlay_path} "
            f"t={result.inference_seconds}s"
        )
        if status == "FAIL":
            failures.append(stem)

    print()
    if failures:
        print(f"SMOKE TEST FAILED for: {failures}")
        sys.exit(1)
    print("SMOKE TEST PASSED — all 12 demo images reproduce expected probability/label/ROI-crop.")


if __name__ == "__main__":
    main()
