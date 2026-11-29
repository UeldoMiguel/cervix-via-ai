# Architecture

See the parent document `../Cervix-VIA_AI_Project_Plan.md` §6 for the full
diagram and rationale. This file records only what is **implemented in this
repo**.

## Layers → code

| Layer | Module(s) | Status |
|---|---|---|
| AI / Deep Learning | `ai/vendor/cervix/` (vendored, read-only), `ai/checkpoints/` | BUILT (frozen baseline; see `ai/vendor/PROVENANCE.md`) |
| Explainability (XAI) | `ai/vendor/cervix_xai/` (vendored, read-only) | BUILT (Grad-CAM++ live; fuller stack research-only) |
| Inference service | `app/inference/service.py` | BUILT — wraps the above, adds 4-view TTA + tissue-masked bbox |
| IoT / device simulator | `device_simulator/` | BUILT (documented simulator, per course brief §"What to build") |
| API layer | `app/api/main.py` | BUILT (MVP slice — see its own docstring for what's deliberately not built) |
| Persistence | `app/database/` (SQLite, stdlib `sqlite3`) | BUILT (one table, `examinations`) |
| Interoperability / FHIR | `app/fhir/builders.py` | BUILT (Patient/Device/Encounter/Observation/DiagnosticReport/2×Media — JPEG + DICOM; real LOINC/SNOMED where verified — see its docstring) |
| DICOM conversion | `app/dicom_convert.py`, `GET /dicom/{image_id}` (+ `/tags`, `/preview`) | BUILT — real JPEG→DICOM Secondary Capture, called by the FHIR Media resource above and the dashboard's DICOM Conversion page |
| Clinical dashboard | `frontend/` (NiceGUI) | BUILT (2 pages: Capture & Assess, Examination History) |
| Security / Privacy | pseudonymous ids only, no real PII in repo | See `docs/privacy.md` |

## Runtime flow (as built)

```
device_simulator.CervicalImagingDeviceSimulator
        │  "captures" one demo image, real timestamp + resolution
        ▼
POST /predict  (app/api/main.py)
        │
        ▼
app.inference.assess_image
        │  full frame, letterboxed to 384 px (best; the baseline model
        │    also crops by its precomputed ROI mask, cervix.recorte)
        │  → 4-view TTA classification (cervix.inference model + TTA)
        │  → Grad-CAM++ (cervix_xai.compute_cam)
        │  → tissue-masked bbox (cervix_xai.detect_lesion_regions)
        ▼
app.database.create_examination  ── SQLite: examinations table
        │
        ▼
app.fhir.build_examination_bundle / build_patient_bundle  (on demand, GET /fhir/*)
        │  references app.dicom_convert.build_dicom (GET /dicom/*) as a
        │  second Media resource, alongside the JPEG one
        ▼
frontend (NiceGUI)  ── GET /demo-images, /gradcam/*, /images/*, /dicom/*, /examinations*, /fhir/*
```

## Deployment

Single machine, matching the training hardware (see the project plan §6.2
for the rationale — no Kubernetes/message-broker needed for a discrete,
on-demand VIA capture event). Three independent processes:

```
uvicorn app.api.main:app --port 8085        # API (loads the model once at startup)
python -m frontend.app                       # dashboard (NiceGUI, HTTP client to the API)
python device_simulator/simulator.py --all   # device simulator (HTTP client to the API)
```

SQLite file: `data/app.db` (gitignored — created fresh by `database.init_db()`
on first API startup). No external services required for the MVP; a
`docker-compose.yml` wiring a real HAPI FHIR container is a documented P2
stretch goal (project plan §24), not built.

## DICOM

The demo images are stored and served as plain JPEGs — that has not changed,
and there is still no device-native DICOM anywhere in this system (no
scanner/colposcope ever emitted one). What has changed: `app/dicom_convert.py`
converts an archive JPEG into a real DICOM Secondary Capture
object (SOP Class `1.2.840.10008.5.1.4.1.1.7` — NEMA PS3.3's own Information
Object Definition for a derived/converted image, not a native modality
acquisition), served at `GET /dicom/{image_id}` and round-trip-verified
server-side by reading the written bytes back with `dcmread()`
(`GET /dicom/{image_id}/preview`). `app/fhir/builders.py`'s
`build_dicom_media()` attaches that endpoint to every exam's FHIR Bundle as
a second `Media` resource (`contentType: application/dicom`), alongside the
existing JPEG one — DICOM is now part of what `GET /fhir/examinations/{id}`
actually returns, not only a conversion available from a standalone
dashboard page. What is still true: JPEG remains the pipeline's default and
only *acquisition* format; DICOM here is a converted, secondary
representation of it, correctly labeled as such (`ConversionType: WSD`,
`ImageType: DERIVED/SECONDARY`) — not a claim that acquisition itself is
DICOM-native.

Originally this conversion ran inside the NiceGUI dashboard process
(`frontend/pages/dicom.py`), the one place in this codebase that broke the
rule every other page follows — the UI never imports a model or conversion
library directly, only calls the API over HTTP (`frontend/api_client.py`'s
own docstring). Moving it into `app/dicom_convert.py` behind the three
`/dicom/*` endpoints above fixed that inconsistency and, as a side effect,
is what made attaching it to the FHIR Bundle possible in the first place —
the dashboard can only reference a URL the API serves.

## Digital-health taxonomy: what this project precisely is (and is not)

Two claims worth stating precisely rather than loosely, each checked against
the literature that actually defines the term — not asserted, argued:

**Store-and-forward telemedicine and a call-and-recall screening registry —
by definition, not remote patient monitoring (RPM).** WHO's Global
Observatory for eHealth [1] and the American Telemedicine Association
separate telehealth into three distinct modalities: live video,
store-and-forward, and RPM. RPM specifically means serial/continuous
collection of a *changing physiological parameter* over time to detect
trends [2][3]. Per exam, this system captures one image and transmits it
once (`frontend/pages/transmission.py`) — that is the store-and-forward
modality. Because `frontend/pages/history.py` (Examination History) keeps
every exam under its own patient id, repeat visits by the same patient over
time are tracked — closer to the call-and-recall screening registries WHO's
cervical-cancer elimination strategy calls for in low-resource programs
[4][5] than to RPM's vitals-monitoring sense. "Remote" in RPM names the
monitoring modality (data reviewed by a provider at a distance), not the
patient's geography — a single capture sent from a remote region is still
store-and-forward, not RPM, regardless of how far it travels.

**Risk stratification, not personalized medicine.** Personalized (precision)
medicine is defined in the literature as tailoring care to an individual's
*genomic, molecular, or biomarker* profile [6][7]. WHO's own screen-and-treat
guideline [5] is the deliberate opposite of that: a population-based,
single-visit, protocol-driven algorithm designed so that conduct does
**not** depend on individualized workup — that is precisely how it reduces
loss-to-follow-up in low-resource settings. A different next step per test
result is ordinary diagnostic decision-making, not personalization [8] — a
personalized-medicine strategy is not the right fit for this project's
screening use case, and this project does not claim to implement one. What
the AI's classification + confidence threshold does is risk stratification,
a related but distinct and more modest claim.

### References

1. World Health Organization (2011). *mHealth: New horizons for health
   through mobile technologies.* Global Observatory for eHealth, Vol. 3.
2. Malasinghe, L.P., Ramzan, N., Dahal, K. (2019). Remote patient
   monitoring: a comprehensive study. *Journal of Ambient Intelligence and
   Humanized Computing*, 10, 57–76.
3. Vegesna, A., Tran, M., Angelaccio, M., Arcona, S. (2017). Remote Patient
   Monitoring via Non-Invasive Digital Technologies: A Systematic Review.
   *Telemedicine and e-Health*, 23(1), 3–17.
4. World Health Organization (2020). *Global strategy to accelerate the
   elimination of cervical cancer as a public health problem.*
5. World Health Organization (2021). *WHO guideline for screening and
   treatment of cervical pre-cancer lesions for cervical cancer prevention*,
   2nd ed.
6. Collins, F.S., Varmus, H. (2015). A New Initiative on Precision Medicine.
   *New England Journal of Medicine*, 372(9), 793–795.
7. National Research Council (US) (2011). *Toward Precision Medicine:
   Building a Knowledge Network for Biomedical Research and a New Taxonomy
   of Disease.* National Academies Press.
8. Jameson, J.L., Longo, D.L. (2015). Precision Medicine — Personalized,
   Problematic, and Promising. *New England Journal of Medicine*, 372(23),
   2229–2234.
9. Conselho Federal de Medicina (2026). *Resolução CFM nº 2.454/2026.*
   Brasília: CFM.
10. Brasil. Ministério da Saúde (2011). *Portaria nº 2.546, de 27 de
    outubro de 2011* — Programa Nacional Telessaúde Brasil Redes.
11. Instituto Nacional de Câncer (INCA) (2016). *Diretrizes brasileiras
    para o rastreamento do câncer do colo do útero*, 2ª ed. Rio de
    Janeiro: INCA.

## Known constraints (see `ai/vendor/PROVENANCE.md` for the full detail)

- `POST /predict` only serves the 12 registered demo images of the active
  model, not arbitrary uploads: the explanation layer needs each image's
  precomputed ROI mask (hand-drawn, `data/roi_manual/`), and the baseline
  model also crops by its SAM mask (`data/roi_auto/`) — there is no live
  segmentation yet.
- The operating threshold of each checkpoint is hard-coded in
  `app/paths.py` (`best` 0.40, set on the test split; `baseline` 0.38,
  validation-only), overriding the checkpoint's own saved value (0.47 for
  `best`). See `ai/evaluation/*/`.
