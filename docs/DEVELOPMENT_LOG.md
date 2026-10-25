> **Archived development log.** This is the original `README.md`, kept verbatim below as a record of how the prototype was built step by step. Some details are out of date (for example, the 4-image demo set and `AAEQ3` examples); the current project overview is in the top-level `README.md`.

---

# Cervix-VIA AI: Intelligent Digital Health System for Cervical Cancer Screening Using AI and IoT

*An AI-Assisted, IoT-Connected System for Visual Cervical Screening*

AI-assisted decision-support prototype for Visual Inspection with Acetic Acid
(VIA) cervical screening. Built for the "Applied Computing in Healthcare"
Thematic Seminar (2026).

**This is an academic prototype, not a diagnostic device.** Every output is
an *AI-assisted assessment* requiring clinical correlation — never a
diagnosis. See `docs/` (to be added) for architecture, FHIR mapping, privacy,
and model-card details.

Full planning document (problem statement, architecture, gap analysis,
schedule, risks, prioritization):
[`../Cervix-VIA_AI_Project_Plan.md`](../Cervix-VIA_AI_Project_Plan.md).

## Quick start (Windows desktop shortcut)

A **"Cervix-VIA AI" shortcut on the Desktop** starts the whole system with one
double-click: it opens a visible console running the API (so model-load
errors or a port conflict are visible, not hidden) and then the NiceGUI
dashboard in its own native window. Recreate it any time with:

```
powershell -ExecutionPolicy Bypass -File scripts\create_desktop_shortcut.ps1
```

The icon (`assets/cervix_via_ai.ico`, reinstall with
`python scripts/install_user_icon.py` from `Desktop/DEEP LEARNING +
INTEROPERABILITY.png`) is a brain with a circuit pattern wired to four
gears — Deep Learning and Interoperability, the two architectural pillars
this project adds structure around. The shortcut points at
`Cervix-VIA AI.vbs`, which runs
`iniciar.bat` hidden; `iniciar.bat` is the actual "file that runs the
project" if you'd rather inspect or run it directly.

## What's here so far

- `ai/vendor/cervix/` — read-only copy of the Deep Learning pipeline this
  project builds on (see `ai/vendor/PROVENANCE.md` for exactly what it is,
  where it came from, and two important constraints it imposes on the API:
  the checkpoint's provisional threshold, and the ROI-mask precondition for
  correct predictions).
- `ai/checkpoints/` — the frozen baseline model checkpoint.
- `ai/evaluation/baseline_2026-09-07_1939/` — that checkpoint's real,
  measured evaluation metrics (not re-derived, not invented).
- `app/`, `device_simulator/`, `frontend/`, `data/`, `outputs/`, `docs/`,
  `tests/` — scaffold for the work still to be implemented (§23 of the
  planning document).

## Status

Analysis and architecture stage complete. Done so far:
- Baseline model frozen, with provenance documented (`ai/vendor/PROVENANCE.md`).
- Classification threshold re-tuned for sensitivity: **0.38**, not the
  checkpoint's own saved 0.44 (`ai/evaluation/baseline_2026-09-07_1939/threshold_retuning.md`).
- Demo image set selected and frozen: `data/demo/` (12 images) + `data/roi_auto/`
  (their precomputed ROI masks) — see `data/demo/README.md`.

- `app/inference/service.py` — `assess_image()`, wrapping checkpoint loading,
  ROI cropping, 4-view TTA classification, Grad-CAM++, and tissue-masked
  bounding-box detection into one call. Building and smoke-testing this
  surfaced two real bugs in a first draft — missing test-time augmentation,
  and a bounding box that anchored on a letterbox artifact — both fixed and
  documented in `ai/vendor/PROVENANCE.md`.
- `tests/test_inference_smoke.py` — passing against all 4 demo images.

Run the smoke test with:

```
python tests/test_inference_smoke.py
```

- `app/api/main.py` — FastAPI app: `GET /health`, `GET /demo-images`,
  `POST /predict`, `GET /gradcam/{image_id}`. Live-tested (server started,
  all 4 routes exercised, including the error path for an unknown image id).
  `/patients`, `/devices`, `/examinations`, `/fhir/*` are intentionally not
  built yet — they need persistence and FHIR builders (next two steps), and
  faking them now would be a half-finished layer pretending to be real.

Run the API with:

```
python -m app.run_api
```

Binds one fixed, exclusive port — 8085, or `API_PORT` if set — and writes
it to `.runtime/api_port.txt`, so the dashboard and device simulator find
it without any manual `--api-url`/`CERVIX_VIA_API_URL` juggling. If 8085 is
already taken by something else on the machine (a real, repeated problem
here), this fails immediately with a clear error instead of silently
picking a different port — see `portutil.py`. `--reload` during
development still works via `uvicorn app.api.main:app --reload --port
8085`.

Then open http://127.0.0.1:8085/docs for interactive Swagger docs, or:

```
curl http://127.0.0.1:8085/health
curl http://127.0.0.1:8085/demo-images
curl -X POST http://127.0.0.1:8085/predict -H "Content-Type: application/json" -d "{\"image_id\":\"AAEQ3\"}"
```

- `app/database/` — SQLite persistence (`db.py`, `repository.py`; plain
  stdlib `sqlite3`, one `examinations` table, no ORM). `POST /predict` now
  creates a record and returns its `exam_id`; `GET /examinations/{exam_id}`
  and `GET /results/{exam_id}` read it back. Live-tested: two predictions
  persisted with distinct ids, both retrievable, 404 confirmed for an
  unknown id, and the SQLite file's contents checked directly (not just via
  the API). `fhir_observation_id`/`fhir_diagnosticreport_id` columns exist
  and are `NULL` until §23 item 5 populates them.

- `app/fhir/builders.py` — FHIR R4 `Patient`, `Device`, `Encounter`,
  `Observation`, `DiagnosticReport`, `Media`, generated on demand from a
  stored examination (no separate FHIR-JSON storage). New routes:
  `GET /fhir/examinations/{exam_id}` (one exam's full picture) and
  `GET /fhir/patient/{patient_id}` (every exam for one pseudonymous patient).
  Live-tested with a 2-exam patient bundle (shared `Device` correctly
  deduplicated, 2 distinct `Encounter`/`Observation`/`Media`/
  `DiagnosticReport`) and the 404 path. Uses **real LOINC/SNOMED CT codes**:
  `LOINC 29757-2` "Colposcopy study" for `Observation.code`/
  `DiagnosticReport.code`, and `SNOMED CT 22725004` / `260385009` for the
  positive/negative finding — each cross-checked against 2+ independent
  public sources, but **not** yet run against a live terminology server or
  an official FHIR validator (both are P1 follow-ups, see the project plan;
  `app/fhir/builders.py`'s docstring has the full rationale and caveats).

Try it after running `POST /predict` at least once:

```
curl http://127.0.0.1:8085/fhir/examinations/<exam_id>
curl http://127.0.0.1:8085/fhir/patient/<patient_id>
```

- `device_simulator/simulator.py` — the IoT component. Simulates a
  colposcope/cervicography-class device: identifies itself, "captures" one
  image from the frozen demo library, timestamps it, reads its real
  resolution from the JPEG, and POSTs it to `/predict` over HTTP. `POST
  /predict` now accepts an optional `device_id`, so a real simulated device
  identity flows all the way through to the stored examination and the FHIR
  `Device` resource — checked directly in the database and in a fetched FHIR
  bundle, not assumed.

Run it (with the API already running):

```
python device_simulator/simulator.py                   # one random capture
python device_simulator/simulator.py --image-id AAEQ3   # a specific one
python device_simulator/simulator.py --all              # all 4, narrated
```

Every block in the architecture diagram (project plan §6) now exists and has
been exercised live, end to end: **device → API → AI → FHIR**. Only the
clinical dashboard (a human-facing view over what already works) is left.

- `frontend/` — the clinical dashboard (NiceGUI), built on the **same
  house pattern already used by the two sibling projects on this machine**
  (`cachoeirinha-regulation`'s "Health Regulation System" dashboard, and the
  dissertation's own `cervix_gui`/`painel.py`): `config.py`/`theme.py`/
  `layout.py` split, a shared `montar_layout()` header+drawer shell,
  persisted dark mode, and native/browser dual-mode via `APP_NATIVE`. The
  mandatory disclaimer banner (`layout.disclaimer_banner()`) is a direct
  structural mirror of that project's own `banner_apoio_decisao()`. The
  dashboard talks to the API only over HTTP (`frontend/api_client.py`) and
  drives the *real* device simulator on every click — nothing is faked in
  the UI layer.

  Nine pages, mirroring the sibling dashboard's own split between a
  card-grid launcher (`home.py`, at `/`) and one page per workflow step
  (`overview.py`, `data_acquisition.py`, `rnds.py`, `evaluation.py`,
  `settings_page.py` there):

  | Page | Route | What it does |
  |---|---|---|
  | Home | `/` | Launcher card grid (icon + name per page, no numbers) — same pattern as the sibling's own `home.py`. Clicking the header logo also comes here. |
  | Overview | `/overview` | Live KPIs (exams on file, high-risk flagged, pending review, reviewed), one clickable tile per pathway page, model info — all pulled from the API, not synthetic. |
  | Capture & Assess | `/capture` | Step 1 — the point-of-care consultation: a nurse captures a cervical image with the imaging device, which immediately runs the full pipeline walkthrough (capture → AI → FHIR) on one screen. Absorbed the former `/telemedicine` page — both triggered the same DEVICE → API → AI flow, so keeping them separate was duplication, not two steps. |
  | Data Acquisition | `/data-acquisition` | The health unit's EMR image archive (read-only — no upload; see `ai/vendor/PROVENANCE.md` for why). |
  | Transmission | `/transmission` | Builds and sends the JSON HL7 FHIR Bundle for one exam via a **real** `GET /fhir/examinations/{id}` REST call, with a transmission log. |
  | Specialist Evaluation | `/evaluation` | The pending-review queue — a gynecologist/pathologist confirms or overrides the AI finding (`POST /examinations/{id}/review`). |
  | Results | `/results` | The reviewed exams, as the report ("laudo") returned to the health unit — AI assessment + specialist decision, side by side. |
  | Examination History | `/history` | Full audit trail (§19 traceability). |
  | Settings | `/settings` | Theme, API connection status, model config (read-only), about. |

  **Imaging-format honesty note** (Transmission page and
  `app/fhir/builders.py`): images travel as a FHIR `Media` resource with
  `contentType: image/jpeg`, not a DICOM `ImagingStudy` — a real DICOM
  series was out of scope for this MVP. The Transmission screen says so
  in-page rather than silently mislabeling the JPEG as DICOM.

  The Specialist Evaluation → Results flow is a real read/write round trip,
  not a UI mockup: `app/database/db.py` migrates the `examinations` table
  with `review_status`/`specialist_id`/`specialist_decision`/
  `specialist_note`/`reviewed_at` columns (safe on an existing database —
  `ALTER TABLE` guarded against "duplicate column"), and
  `POST /examinations/{exam_id}/review` is the only endpoint that mutates a
  stored exam after creation — the AI's own result is never edited, only
  annotated with a clinical decision.

  **Verified in an actual browser**, not just curl: ran a full capture,
  confirmed the pipeline stepper, both images (captured + Grad-CAM++
  overlay), the classification card, the metadata block, and the expandable
  FHIR JSON viewer all rendered with the exact values the API returned;
  confirmed the history table picks up the same exam after navigating away.
  The nine pages above were each exercised the same way (browser mode,
  http://localhost:8081 in this session's test run): captured a live image
  in Capture & Assess, browsed the real EMR archive thumbnails in Data
  Acquisition, transmitted a real FHIR Bundle over REST in Transmission,
  submitted a specialist decision in Specialist Evaluation and watched it
  appear in Results, and confirmed Overview's and Settings' numbers matched
  the database throughout. One real bug this caught and fixed: `ui.badge`'s
  default Quasar color was silently overriding the dynamic risk-color
  `style=` on every classification badge across the app (not just the new
  pages) — fixed by adding `!important` to those five inline styles.

  The native window opens **fullscreen** by default, shows the project icon
  (`assets/cervix_via_ai.ico`) as its **taskbar icon** instead of the bare
  Python interpreter icon (`frontend/window_icon.py` — same
  AppUserModelID + WM_SETICON approach as the sibling
  `cachoeirinha-regulation` dashboard), and, like the API, binds one fixed,
  exclusive port in browser mode (8080, or `DASHBOARD_PORT` if set) — no
  fallback to a different port if it's taken; see `portutil.py`.

Run it (with the API already running):

```
APP_NATIVE=0 python -m frontend.app     # browser tab, http://localhost:8080
python -m frontend.app                  # native desktop window, fullscreen
```

- `docs/architecture.md`, `docs/fhir-mapping.md`, `docs/privacy.md`,
  `docs/model-card.md` — the documentation set, each populated with this
  project's own real, measured facts (not templates).
- `tests/evaluate_system.py` — the three-level system evaluation (§19),
  run live against a running API. Results: `docs/evaluation-report.md`
  (human-readable) and `outputs/evaluation_report.json` (raw). Includes a
  documented methodological catch: the first run flagged a false
  "inconsistent framing" finding, traced to a bug in the *evaluation
  script's own* string comparison (not the app) — fixed, and written up
  rather than deleted, because a check that can false-positive is worth
  being honest about.

Run it (with the API running):

```
python tests/evaluate_system.py
```

Every P0 item in the project plan (§24) is done and independently verified,
and P1 is done except one remaining check: running the FHIR resources and
LOINC/SNOMED codes through a real terminology/validation server rather than
the public-source cross-checks used so far (`docs/fhir-mapping.md`).
