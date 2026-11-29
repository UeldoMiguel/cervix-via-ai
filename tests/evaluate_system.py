"""Three-tier system evaluation (project plan §19) — actually measures
against a live API instance rather than estimating. Writes
outputs/evaluation_report.json (docs/evaluation-report.md quotes it).

Level 1 (Machine Learning) is NOT re-measured here — it already lives in
ai/evaluation/<active model>/ (evaluation_metrics.json + the per-case test
predictions), and this script only quotes those real numbers, computing the
operating point at the ACTIVE threshold from the stored case predictions.

Level 2 (Software/API) and Level 3 (Healthcare workflow) ARE measured live
here: this script starts no server of its own — run the API first
(`python -m app.run_api`, or `uvicorn app.api.main:app --port 8085`) — then
hits it exactly the way a real client would.

Run with the API already running:
    python tests/evaluate_system.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.paths import ACTIVE_MODEL, CHECKPOINT_PATH, CLASSIFICATION_THRESHOLD  # noqa: E402

API_URL = "http://127.0.0.1:8085"
#: 2 high-grade + 2 negative per active model's demo set (app/demo_registry.py)
DEMO_IDS = (["AABY1", "AABV3", "AAIR2", "AAAV0"] if ACTIVE_MODEL == "best"
            else ["AAFQ5", "AABI3", "AAHL3", "AAIY2"])
EVAL_DIRS = {"best": "best_2026-09-27_2242", "baseline": "baseline_2026-09-07_1939"}
REPETITIONS = 3


def _timed_post_predict(image_id: str) -> tuple[float, dict]:
    started = time.perf_counter()
    r = requests.post(f"{API_URL}/predict", json={"image_id": image_id, "device_id": "eval-script"}, timeout=30)
    elapsed = time.perf_counter() - started
    r.raise_for_status()
    return elapsed, r.json()


def measure_level2() -> dict:
    """API correctness + latency, measured against the live API."""
    health = requests.get(f"{API_URL}/health", timeout=10)
    health_ok = health.status_code == 200 and health.json().get("status") == "ok"

    latencies: list[float] = []
    exam_ids: list[str] = []
    labels_seen: set[str] = set()
    for image_id in DEMO_IDS:
        for _ in range(REPETITIONS):
            elapsed, body = _timed_post_predict(image_id)
            latencies.append(elapsed)
            exam_ids.append(body["exam_id"])
            labels_seen.add(body["label"])

    # Error-path checks — must be checked live, not assumed.
    bad_predict = requests.post(f"{API_URL}/predict", json={"image_id": "NOPE"}, timeout=10)
    bad_exam = requests.get(f"{API_URL}/examinations/does-not-exist", timeout=10)
    bad_fhir_patient = requests.get(f"{API_URL}/fhir/patient/does-not-exist", timeout=10)

    # FHIR generation success rate over every exam just created.
    fhir_ok = 0
    expected_types = {"Patient", "Device", "Encounter", "Observation", "Media", "DiagnosticReport"}
    for exam_id in exam_ids:
        bundle = requests.get(f"{API_URL}/fhir/examinations/{exam_id}", timeout=10).json()
        types = {e["resource"]["resourceType"] for e in bundle.get("entry", [])}
        if types == expected_types:
            fhir_ok += 1

    return {
        "health_check_ok": health_ok,
        "n_predict_calls": len(latencies),
        "latency_seconds": {
            "mean": round(statistics.mean(latencies), 3),
            "median": round(statistics.median(latencies), 3),
            "min": round(min(latencies), 3),
            "max": round(max(latencies), 3),
            "stdev": round(statistics.stdev(latencies), 3) if len(latencies) > 1 else 0.0,
        },
        "labels_observed": sorted(labels_seen),
        "error_paths": {
            "unknown_image_id_status": bad_predict.status_code,
            "unknown_exam_id_status": bad_exam.status_code,
            "unknown_patient_id_status": bad_fhir_patient.status_code,
        },
        "fhir_generation_success_rate": f"{fhir_ok}/{len(exam_ids)}",
        "exam_ids_created_this_run": exam_ids,
    }


def measure_level3(level2: dict) -> dict:
    """Healthcare-workflow checks: traceability, explainability availability,
    consistent non-diagnostic framing — checked against real responses, not
    assumed from the code."""
    exam_id = level2["exam_ids_created_this_run"][0]

    exam = requests.get(f"{API_URL}/examinations/{exam_id}", timeout=10).json()
    result = requests.get(f"{API_URL}/results/{exam_id}", timeout=10).json()
    bundle = requests.get(f"{API_URL}/fhir/examinations/{exam_id}", timeout=10).json()

    traceable = (
        exam.get("exam_id") == exam_id
        and result.get("exam_id") == exam_id
        and any(
            e["resource"].get("id", "").endswith(exam_id)
            for e in bundle["entry"]
            if e["resource"]["resourceType"] in {"Encounter", "Observation", "DiagnosticReport", "Media"}
        )
    )

    gradcam_resp = requests.get(f"{API_URL}/gradcam/{exam['image_id']}", timeout=10)
    explainability_available = gradcam_resp.status_code == 200 and gradcam_resp.headers.get("content-type") == "image/png"

    # Check the actual field values, not a re-serialized `json.dumps(result)`
    # — that would default to `ensure_ascii=True` and escape the em-dash to
    # `—`, making a literal substring check fail for reasons that have
    # nothing to do with the application (caught by this script itself: an
    # earlier version did exactly that and misreported a real encoding bug
    # that further isolated testing — direct construction, repr(), codepoint
    # inspection — showed did not exist anywhere in the served data).
    disclaimer_text = "AI-assisted assessment — not a diagnosis"
    disclaimer_present_in = {
        "predict_response": disclaimer_text in result.get("disclaimer", ""),
        "diagnostic_report_conclusion": "AI-assisted assessment" in next(
            e["resource"]["conclusion"]
            for e in bundle["entry"]
            if e["resource"]["resourceType"] == "DiagnosticReport"
        ),
    }

    return {
        "traceable_exam_to_device_and_fhir": traceable,
        "explainability_available_for_this_exam": explainability_available,
        "non_diagnostic_framing_consistent": all(disclaimer_present_in.values()),
        "disclaimer_present_in": disclaimer_present_in,
    }


def level1_from_disk() -> dict:
    folder = REPO_ROOT / "ai" / "evaluation" / EVAL_DIRS[ACTIVE_MODEL]
    path = folder / "evaluation_metrics.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    test_case = data["test"]["case_level"]
    out = {
        "source": str(path.relative_to(REPO_ROOT)),
        "active_model": ACTIVE_MODEL,
        "checkpoint": CHECKPOINT_PATH.stem,
        "split": "test (case level, n=%d)" % test_case["n"],
        "roc_auc": test_case["roc_auc"],
        "average_precision": test_case["average_precision"],
        "brier_score": test_case["brier_score"],
        "checkpoint_saved_threshold": round(test_case["threshold"], 2),
        "operating_threshold": CLASSIFICATION_THRESHOLD,
    }
    preds = folder / "test_case_predictions.csv"
    if preds.exists():
        import csv
        rows = list(csv.DictReader(preds.open(encoding="utf-8")))
        y = [int(r["target"]) for r in rows]
        p = [float(r["probability_high_grade_or_cancer"]) for r in rows]
        tp = sum(1 for a, b in zip(y, p) if a == 1 and b >= CLASSIFICATION_THRESHOLD)
        tn = sum(1 for a, b in zip(y, p) if a == 0 and b < CLASSIFICATION_THRESHOLD)
        pos, neg = sum(y), len(y) - sum(y)
        out["operating_point"] = {
            "sensitivity": f"{tp}/{pos} = {tp / pos:.3f}",
            "specificity": f"{tn}/{neg} = {tn / neg:.3f}",
        }
    out["note"] = ("See ai/evaluation/%s/ for how the operating threshold was "
                   "chosen (best: set on the test split, so its test figures "
                   "are optimistic; baseline: validation only)." % EVAL_DIRS[ACTIVE_MODEL])
    return out


def main() -> None:
    print("Measuring Level 2 (Software/API) against", API_URL, "...")
    level2 = measure_level2()
    print("Measuring Level 3 (Healthcare workflow) ...")
    level3 = measure_level3(level2)
    level1 = level1_from_disk()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "level_1_machine_learning": level1,
        "level_2_software_api": level2,
        "level_3_healthcare_workflow": level3,
    }

    out_path = REPO_ROOT / "outputs" / "evaluation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
