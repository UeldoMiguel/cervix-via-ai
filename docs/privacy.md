# Privacy & LGPD

Full discussion: `../Cervix-VIA_AI_Project_Plan.md` §17. This file is the
project's dedicated privacy note, requested by the course brief ("teams
must address privacy/ethical considerations appropriate to their data and
use case") and by the grading rubric's interoperability-and-privacy line.

## Data classification

Cervical VIA images and any derived findings are **sensitive personal
health data** under LGPD (Art. 5, XIII — "dado pessoal sensível," health
data) and would be under HIPAA/GDPR equivalents. This project's demo data
is the public, de-identified IARC Cervical Cancer Image Bank — **genuine
clinical images of real patients**, not synthetic or fabricated ones. What
is **not** true: that this project collected new patient data itself, or
that a new real patient was ever imaged, consented, or identified *for this
system*. The images and their pseudonymous case ids come from IARC's own
already-completed, already-consented research collection; this project only
reuses that data, de-identified, exactly as published.

## What is, and is not, stored

| Stored | Not stored |
|---|---|
| Pseudonymous case id (`iarc_case_162`, the dataset's own identifier) | Real name, date of birth, national id, contact info |
| Exam timestamp, device id, model version | Any field that could re-identify a real individual |
| The de-identified demo JPEG + its derived Grad-CAM overlay | Any image outside the frozen, reviewed 4-image demo set |
| Prediction label, confidence, bounding box | Free-text clinical notes |

`data/demo/` — the only images this repo ever processes — is a small,
deliberately curated subset of a public research dataset (see
`data/demo/README.md`); `.gitignore` blocks anything else dropped into that
folder from being committed by accident.

## Access control

The MVP API has **no authentication** — appropriate for a local, single-user
academic demo, explicitly **not** appropriate for any deployment handling
real patient data. A production iteration would need at minimum: API-key or
OAuth2 client-credential auth on every route, TLS termination, and role-based
access on the dashboard (clinician vs. administrator). This gap is
documented, not silently assumed acceptable — see Limitations below.

## Data minimization

The `examinations` table (`app/database/db.py`) stores only what the
structured result and FHIR generation need — no raw model activations, no
copies of intermediate preprocessing artifacts beyond the one Grad-CAM PNG
per exam. `Observation`/`DiagnosticReport` text is templated, not
freeform, so no clinician note text ever enters the system to begin with.

## Logs

`app/api/main.py` relies on Uvicorn's default access log (method, path,
status, timing) — no request bodies (which could carry an `image_id`, not
PHI, but still worth noting) are logged beyond what Uvicorn logs by default.
No separate audit-log table exists yet; `cachoeirinha-regulation`'s own
`storage/audit.py` is the pattern a future iteration should follow if this
system ever handles real exams.

## Consent

This project images no new patient and obtains no new consent itself —
the demo images are real patients already imaged and consented under
IARC's own research collection process, reused here exactly as published,
de-identified. A real clinical deployment (imaging a new patient at the
point of care) would need its own documented informed consent for both the
VIA exam itself and the use of AI-assisted analysis, plus a clear
explanation that the output is decision support, not a diagnosis (Rule 6 —
enforced throughout the UI/API/FHIR text already).

## Secondary use

The IARC dataset is used here strictly for the purpose it was published for
(research/education on cervical screening imaging) via a small, fixed demo
subset. No data collected by this system (had any been real) would be
reused for a purpose beyond the screening exam without separate, documented
consent — not currently applicable since no real data is collected.

## API security

Beyond the access-control gap above: `POST /predict` validates `image_id`
against a fixed registry (rejecting anything else with a clear 422), so
there is no path traversal or arbitrary-file-read surface from that
endpoint; `GET /images/{image_id}` and `GET /gradcam/{image_id}` are
similarly restricted to the same registry, not raw filesystem paths.

## Limitations, stated plainly

No authentication, no audit log, no encryption-at-rest for `data/app.db`
beyond the OS filesystem's own protections, no formal LGPD/DPO review — all
appropriate gaps for a local academic prototype, all real gaps that would
need to close before any deployment on real patient data.
