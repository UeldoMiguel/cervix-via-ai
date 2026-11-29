"""HL7 FHIR R4 resource builders for one stored examination.

Scope decision (project plan §9): minimal profile — Patient, Device,
Encounter, Observation, DiagnosticReport, and two Media resources (the
archive JPEG, `build_media`, and a DICOM Secondary Capture converted from
it on demand, `build_dicom_media` — see app/dicom_convert.py). NOT
ImagingStudy — there is no DICOM series, only one converted image (see
docs/architecture.md's DICOM note) — and nothing beyond this list
(Rule 10: no scope inflation).

Terminology — real LOINC/SNOMED CT where a defensible match exists:

- `LOINC 29757-2` "Colposcopy study" — used for `Observation.code` and
  `DiagnosticReport.code`. VIA/tele-cervicography is not byte-for-byte
  identical to a full colposcopy procedure, but it is the same clinical act
  (enlarged visual inspection of the cervix after acetic acid) that the
  Nature reference paper (Ouh et al. 2024) itself treats as interchangeable
  with colposcopic impression grading — so reusing LOINC's colposcopy
  document/study code for both the observation and the report is a
  reasonable, not a forced, fit.
- `SNOMED CT 22725004` "High-grade squamous intraepithelial lesion
  (morphologic abnormality)" — `Observation.valueCodeableConcept` when the
  model predicts `high_grade_or_cancer`.
- `SNOMED CT 260385009` "Negative (qualifier value)" — same field when the
  model predicts `negative_or_low_grade`.

Honesty notes, so nobody mistakes this for more than it is:

- These three codes were identified via web search in September 2026 and
  cross-checked against at least two independent sources each (LOINC's own
  site for 29757-2; NCBO BioPortal + FindACode + SNOMED Browser for the two
  SNOMED codes) — they were NOT looked up against a live terminology server
  (e.g. `tx.fhir.org`, a UMLS API key, or a licensed SNOMED CT browser with
  full version/hierarchy confirmation). Treat "cross-checked against public
  secondary sources" and "verified against an authoritative terminology
  server" as different claims; only the first is made here. Running these
  through a real terminology service before the final submission is a P1
  follow-up in the project plan, not something to silently assume already
  done.
- There is no LOINC/SNOMED concept for "AI-assisted VIA classification"
  itself (that is inherently a local, derived observation) — binding
  `Observation.code` to the colposcopy study code is the closest real-world
  anchor available, not a claim that a coded standard for AI-based VIA
  triage exists yet.
- These are plain dicts built by hand from FHIR R4's published resource
  shapes, matched against this project's own knowledge of the spec — they
  have NOT been run through an official FHIR validator (e.g. the HL7
  validator or a HAPI FHIR server's own validation endpoint). Same
  distinction as above: "structurally FHIR-shaped" is not "spec-validated."
- Every DiagnosticReport.conclusion is worded as an "AI-assisted assessment"
  requiring clinical correlation — never "diagnosis" (Rule 6).

Resources are generated on demand from the stored `ExaminationRecord`, not
persisted as their own JSON blobs — SQLite stores the facts, FHIR is a view
over them. Deterministic ids (derived from exam_id) mean re-requesting the
same exam's FHIR always returns resources with the same ids.
"""

from __future__ import annotations

from typing import Any

from ..database.repository import ExaminationRecord

LOCAL_SYSTEM = "http://cervix-via-ai.example.org/fhir/CodeSystem/observation-codes"
LOINC_SYSTEM = "http://loinc.org"
SNOMED_SYSTEM = "http://snomed.info/sct"

#: LOINC 29757-2 "Colposcopy study" — see module docstring for the fit
#: rationale and its verification caveat.
COLPOSCOPY_STUDY_LOINC = {
    "system": LOINC_SYSTEM,
    "code": "29757-2",
    "display": "Colposcopy study",
}

_LABEL_TEXT = {
    "negative_or_low_grade": "No high-risk pattern detected (AI-assisted)",
    "high_grade_or_cancer": "High-risk pattern detected (AI-assisted)",
}

#: SNOMED CT codes for the Observation's coded value — see module docstring.
_LABEL_SNOMED = {
    "negative_or_low_grade": {
        "system": SNOMED_SYSTEM,
        "code": "260385009",
        "display": "Negative (qualifier value)",
    },
    "high_grade_or_cancer": {
        "system": SNOMED_SYSTEM,
        "code": "22725004",
        "display": "High-grade squamous intraepithelial lesion (morphologic abnormality)",
    },
}


def _slug(value: str) -> str:
    """FHIR ids must match [A-Za-z0-9\\-\\.]{1,64} — no underscores."""
    return value.replace("_", "-").replace(" ", "-").lower()


def build_patient(patient_id: str) -> dict[str, Any]:
    """Minimal, pseudonymous Patient — no name, birth date, or national id (§17)."""
    return {
        "resourceType": "Patient",
        "id": _slug(patient_id),
        "meta": {"profile": []},
        "identifier": [
            {
                "system": "http://cervix-via-ai.example.org/fhir/pseudonymous-id",
                "value": patient_id,
            }
        ],
    }


def build_device(device_id: str) -> dict[str, Any]:
    return {
        "resourceType": "Device",
        "id": _slug(device_id),
        "deviceName": [{"name": device_id, "type": "user-friendly-name"}],
        "type": {
            "coding": [
                {
                    "system": LOCAL_SYSTEM,
                    "code": "cervical-imaging-source",
                }
            ],
            "text": "Cervical imaging acquisition source (device simulator or demo library)",
        },
    }


def build_encounter(record: ExaminationRecord) -> dict[str, Any]:
    encounter_id = f"encounter-{record.exam_id}"
    return {
        "resourceType": "Encounter",
        "id": encounter_id,
        "status": "finished",
        "class": {
            "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
            "code": "AMB",
            "display": "ambulatory",
        },
        "type": [
            {"text": "Visual Inspection with Acetic Acid (VIA) cervical screening exam"}
        ],
        "subject": {"reference": f"Patient/{_slug(record.patient_id)}"},
        "period": {"start": record.created_at},
    }


def build_observation(record: ExaminationRecord) -> dict[str, Any]:
    observation_id = f"observation-{record.exam_id}"
    return {
        "resourceType": "Observation",
        "id": observation_id,
        "status": "final",
        "category": [
            {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                        "code": "exam",
                    }
                ]
            }
        ],
        "code": {
            "coding": [COLPOSCOPY_STUDY_LOINC],
            "text": "VIA / colposcopic visual assessment — AI-assisted (see builders.py docstring for the LOINC fit rationale)",
        },
        "subject": {"reference": f"Patient/{_slug(record.patient_id)}"},
        "encounter": {"reference": f"Encounter/encounter-{record.exam_id}"},
        "effectiveDateTime": record.created_at,
        "device": {"reference": f"Device/{_slug(record.device_id)}"},
        "valueCodeableConcept": {
            "coding": [_LABEL_SNOMED[record.prediction_label]],
            "text": _LABEL_TEXT[record.prediction_label],
        },
        "component": [
            {
                "code": {"text": "AI confidence (probability of high-grade lesion)"},
                "valueQuantity": {
                    "value": round(record.confidence, 4),
                    "system": "http://unitsofmeasure.org",
                    "code": "1",
                },
            },
            {
                "code": {"text": "Decision threshold applied"},
                "valueQuantity": {
                    "value": record.threshold,
                    "system": "http://unitsofmeasure.org",
                    "code": "1",
                },
            },
        ],
        "method": {"text": (
            f"AI-assisted image analysis — EfficientNet-B4 classifier, model "
            f"{record.model_version}; explained by Grad-CAM++, Grad-CAM, "
            "HiResCAM and Eigen-CAM (class-agnostic control) with consensus "
            "and MERGE"
        )},
        "note": [
            {
                "text": (
                    "AI-assisted assessment, not a diagnosis. "
                    f"Recommendation: {record.recommendation}"
                )
            }
        ],
    }


def build_media(record: ExaminationRecord) -> dict[str, Any]:
    media_id = f"media-{record.exam_id}"
    return {
        "resourceType": "Media",
        "id": media_id,
        "status": "completed",
        "type": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/media-type",
                    "code": "image",
                }
            ]
        },
        "subject": {"reference": f"Patient/{_slug(record.patient_id)}"},
        "encounter": {"reference": f"Encounter/encounter-{record.exam_id}"},
        "createdDateTime": record.created_at,
        "content": {
            "contentType": "image/jpeg",
            "url": f"/images/{record.image_id}",
            "title": f"{record.image_id}.jpg (VIA, after acetic acid)",
        },
        "note": [{"text": (
            f"Explainability: acetowhite-epithelium overlay at GET "
            f"/gradcam/{record.image_id}; multi-method XAI panel (Grad-CAM++, "
            f"Grad-CAM, HiResCAM, Eigen-CAM, consensus and MERGE) at GET "
            f"/xai-panel/{record.image_id}"
        )}],
    }


def build_dicom_media(record: ExaminationRecord) -> dict[str, Any]:
    """A second `Media` resource for the same exam, alongside `build_media`'s
    JPEG one: the same image, converted on demand into a real DICOM
    Secondary Capture by `GET /dicom/{image_id}` (see app/dicom_convert.py).
    This is what makes DICOM part of what Transmission actually sends,
    rather than only a standalone conversion demo (frontend/pages/dicom.py)
    with no connection to the interoperability layer. Still not an
    `ImagingStudy` — this project has no DICOM series, only a converted
    single image (see docs/architecture.md's "DICOM" section) — Secondary
    Capture is the DICOM Information Object Definition for exactly that."""
    return {
        "resourceType": "Media",
        "id": f"media-dicom-{record.exam_id}",
        "status": "completed",
        "type": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/media-type",
                    "code": "image",
                }
            ]
        },
        "subject": {"reference": f"Patient/{_slug(record.patient_id)}"},
        "encounter": {"reference": f"Encounter/encounter-{record.exam_id}"},
        "createdDateTime": record.created_at,
        "content": {
            "contentType": "application/dicom",
            "url": f"/dicom/{record.image_id}",
            "title": f"{record.image_id}.dcm (DICOM Secondary Capture, converted from JPEG)",
        },
        "note": [
            {
                "text": (
                    "Generated on demand from the archive JPEG — Secondary "
                    "Capture (Service-Object Pair (SOP) Class 1.2.840.10008.5.1.4.1.1.7), not a "
                    "device-native DICOM acquisition. See "
                    "docs/architecture.md, 'DICOM'."
                )
            }
        ],
    }


def build_diagnostic_report(record: ExaminationRecord) -> dict[str, Any]:
    report_id = f"diagnosticreport-{record.exam_id}"
    return {
        "resourceType": "DiagnosticReport",
        "id": report_id,
        "status": "final",
        "category": [{"text": "Obstetrics & Gynecology"}],
        "code": {
            "coding": [COLPOSCOPY_STUDY_LOINC],
            "text": "VIA cervical screening — AI-assisted decision-support report",
        },
        "subject": {"reference": f"Patient/{_slug(record.patient_id)}"},
        "encounter": {"reference": f"Encounter/encounter-{record.exam_id}"},
        "effectiveDateTime": record.created_at,
        "issued": record.created_at,
        "result": [{"reference": f"Observation/observation-{record.exam_id}"}],
        "media": [
            {
                "comment": "Original VIA image (JPEG)",
                "link": {"reference": f"Media/media-{record.exam_id}"},
            },
            {
                "comment": "DICOM Secondary Capture (converted from the JPEG)",
                "link": {"reference": f"Media/media-dicom-{record.exam_id}"},
            },
        ],
        "conclusion": (
            f"AI-assisted assessment: {_LABEL_TEXT[record.prediction_label]}. "
            f"{record.recommendation} "
            "This is decision-support output from an academic prototype, "
            "not a diagnosis — requires clinical correlation."
        ),
    }


def build_examination_bundle(record: ExaminationRecord) -> dict[str, Any]:
    """One exam's full FHIR picture — Patient, Device, Encounter, Observation,
    DiagnosticReport, Media — as a `collection` Bundle."""
    resources = [
        build_patient(record.patient_id),
        build_device(record.device_id),
        build_encounter(record),
        build_observation(record),
        build_media(record),
        build_dicom_media(record),
        build_diagnostic_report(record),
    ]
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [{"resource": r} for r in resources],
    }


def build_patient_bundle(patient_id: str, records: list[ExaminationRecord]) -> dict[str, Any]:
    """All exams on file for one (pseudonymous) patient, as a `searchset`
    Bundle — one Patient resource plus every exam's Encounter/Observation/
    DiagnosticReport/Media. Used by GET /fhir/patient/{patient_id}."""
    resources: list[dict[str, Any]] = [build_patient(patient_id)]
    seen_devices: set[str] = set()
    for record in records:
        if record.device_id not in seen_devices:
            resources.append(build_device(record.device_id))
            seen_devices.add(record.device_id)
        resources.extend(
            [
                build_encounter(record),
                build_observation(record),
                build_media(record),
                build_dicom_media(record),
                build_diagnostic_report(record),
            ]
        )
    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(records),
        "entry": [{"resource": r} for r in resources],
    }
