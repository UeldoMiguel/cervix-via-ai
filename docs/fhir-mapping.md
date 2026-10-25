# FHIR mapping (MVP profile)

Full rationale: `../Cervix-VIA_AI_Project_Plan.md` §9. Same table format as
the sibling `cachoeirinha-regulation` project's own `docs/fhir-mapping.md`.

## Resource profile

| Canonical | FHIR R4 | Builder |
|---|---|---|
| Patient (pseudonymous) | `Patient` | `builders.build_patient` |
| Acquisition device | `Device` | `builders.build_device` |
| The VIA exam visit | `Encounter` | `builders.build_encounter` |
| AI structured finding | `Observation` | `builders.build_observation` |
| The captured image | `Media` | `builders.build_media` |
| Human-facing report | `DiagnosticReport` | `builders.build_diagnostic_report` |

**Why `Media`, not `ImagingStudy`:** `ImagingStudy` models a DICOM-style
multi-series study this project does not have (a single JPEG per exam, no
DICOM server) — see `docs/architecture.md`'s DICOM note. `Media` is the FHIR
R4 resource meant for exactly this case: one clinical photograph.

**Resources explicitly not built** (out of MVP scope, project plan §9/§24):
`Practitioner`, `RiskAssessment` (a natural P2 extension — `cachoeirinha-regulation`
already uses it for its own model output, so there's a working precedent to
follow), `Condition`, `ServiceRequest`.

## Terminology — real codes, with their verification status stated plainly

| Field | Code | System | Verification |
|---|---|---|---|
| `Observation.code` / `DiagnosticReport.code` | `29757-2` "Colposcopy study" | LOINC (`http://loinc.org`) | Confirmed directly on loinc.org |
| `Observation.valueCodeableConcept` (positive) | `22725004` "High-grade squamous intraepithelial lesion" | SNOMED CT (`http://snomed.info/sct`) | Cross-checked: NCBO BioPortal, FindACode, SNOMED Browser |
| `Observation.valueCodeableConcept` (negative) | `260385009` "Negative (qualifier value)" | SNOMED CT | Cross-checked: FindACode, SNOMED glossary docs |

**What "verification" means here, precisely** (see `app/fhir/builders.py`'s
own docstring for the full statement): these three codes were found via web
search in September 2026 and cross-checked against 2+ independent public
sources each. They were **not** looked up against a live terminology server
(`tx.fhir.org`, a UMLS API key, or a licensed SNOMED CT browser with full
version/hierarchy confirmation). Running them through a real terminology
service before final submission is a **P1 follow-up** (project plan §24),
not something silently assumed already done.

**Why LOINC 29757-2 for a VIA exam, not a full colposcopy:** VIA/tele-
cervicography is not byte-for-byte identical to a full colposcopy procedure,
but it is the same clinical act (enlarged visual inspection of the cervix
after acetic acid) that the Nature reference paper (Ouh et al. 2024) itself
treats as interchangeable with colposcopic impression grading. There is no
LOINC/SNOMED concept for "AI-assisted VIA classification" itself — binding
to the colposcopy study code is the closest defensible real-world anchor,
not a claim that a coded standard for AI-based VIA triage exists.

## Validation status

These resources are hand-built against known FHIR R4 shapes and have **not**
been run through an official validator (the HL7 validator, or a HAPI FHIR
server's own `$validate` operation). "Structurally FHIR-shaped" and
"spec-validated" are different claims; only the first is made here. A
`docker-compose`-launched HAPI FHIR instance (project plan §24, P2) would be
the natural way to close this gap — POST each bundle to it and read back the
`OperationOutcome`.

## Example — one full Bundle

Fetch a real one from a running instance:

```
curl http://127.0.0.1:8085/fhir/examinations/<exam_id>
curl http://127.0.0.1:8085/fhir/patient/<patient_id>
```

No static example is checked into this file — every bundle here is
generated deterministically from a real, stored examination, and the repo
already has a live way to produce one rather than a copy that could drift
from the actual builder code.
