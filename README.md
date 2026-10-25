# Cervix-VIA AI

**Intelligent Digital Health System for Cervical Cancer Screening Using AI and IoT**
*An AI-assisted, IoHT-connected system for visual cervical screening (VIA).*

> **Academic prototype. This system does not diagnose and does not replace
> medical evaluation.** Every output is an *AI-assisted assessment* that a
> clinician must independently review against the image before any clinical
> decision. It is not a certified medical device (no ANVISA / FDA approval).

## Course context

Implementation project for **Applied Computing in Healthcare**, Postgraduate
Program in Applied Computing, Vale do Rio dos Sinos University (Unisinos),
São Leopoldo, 2026.

Team: Caio Ternus, Henrique Bohn, Miguel Plentz.

## Health problem

Cervical cancer is a major public-health problem, especially in low- and
middle-income countries, and screening is the main tool for early detection
and mortality reduction. **Visual inspection with acetic acid (VIA)** is a
low-cost screening method: acetic acid temporarily whitens dysplastic tissue
and an examiner looks for suspicious areas, often followed by immediate
ablative treatment ("screen-and-treat"). Its weaknesses are strong examiner
dependence, high inter-observer variability and high rates of overtreatment.

Cervix-VIA AI explores how an AI classifier, visual explanations and
standards-based data exchange can support the person doing the VIA exam —
always leaving the decision to the clinician.

## What it does

The system covers a six-step clinical pathway, from image capture to the
report returned to the health unit:

| Step | Dashboard page | What happens |
|---|---|---|
| 1 | Capture & Assess | A simulated imaging device (IoHT) captures a VIA image; the AI classifies it immediately. |
| 2 | Data Acquisition | Image and exam metadata are kept in the health-unit archive. |
| 3 | DICOM Conversion | The JPEG is converted on demand into a real DICOM Secondary Capture. |
| 4 | Transmission | The exam is encoded as an HL7 FHIR R4 Bundle and sent over REST. |
| 5 | Specialist Evaluation | A specialist confirms, overrides or flags the AI finding as inconclusive. The AI result is never edited, only annotated. |
| 6 | Results | AI assessment plus specialist decision, returned to the originating unit. |

Main features:

- **Classification** of one VIA image as `negative_or_low_grade` or
  `high_grade_or_cancer`, with a confidence score. EfficientNet-B4 with ROI
  cropping, 4-view test-time augmentation and an operating threshold of
  **0.38**, re-tuned to favor sensitivity.
- **Explainability:** an *Acetowhite epithelium (CIELAB)* overlay (a
  non-learned colorimetric analysis, not the model's attention) and an *XAI
  multi-method panel* (Grad-CAM++, Grad-CAM, Eigen-CAM and their consensus).
  These are interpretation aids, not proof of a lesion.
- **Interoperability:** HL7 FHIR R4 resources (`Patient`, `Device`,
  `Encounter`, `Observation`, `DiagnosticReport`, `Media`) with LOINC
  29757-2 and SNOMED CT codes, plus DICOM PS3 Secondary Capture files.
- **REST API** (FastAPI) and **clinical dashboard** (NiceGUI) with a
  pipeline strip, specialist review round trip and examination history.
- **Device simulator** that plays the role of a cervicography camera.
- **Persistence** in SQLite (one `examinations` table) with a traceable
  record of each AI result and each specialist decision.

## Technologies

| Area | Tools |
|---|---|
| Language | Python 3.14 (developed and verified on this version) |
| Deep learning | PyTorch 2.11, torchvision (EfficientNet-B4), scikit-learn, OpenCV, Pillow, NumPy, pandas |
| Explainability | pytorch-grad-cam, CIELAB colorimetry, matplotlib |
| API | FastAPI, Uvicorn, Pydantic |
| Interoperability | HL7 FHIR R4 (JSON over REST), DICOM via pydicom |
| Dashboard | NiceGUI, pywebview (native window), Plotly |
| Storage | SQLite (standard-library `sqlite3`) |
| Device simulator | `requests` |

## Project structure

```
cervix-via-ai/
├── ai/
│   ├── vendor/              # read-only copy of the `cervix` / `cervix_xai` packages (see PROVENANCE.md)
│   ├── checkpoints/         # model weights (NOT in the repository, see "Model checkpoint")
│   └── evaluation/          # measured metrics of the frozen baseline checkpoint
├── app/
│   ├── api/                 # FastAPI application (main.py)
│   ├── inference/           # assess_image(): ROI crop, TTA, overlays, bounding box
│   ├── database/            # SQLite schema and repository
│   ├── fhir/                # FHIR R4 builders
│   ├── schemas/             # Pydantic models
│   ├── demo_registry.py     # the 12 registered demo images
│   ├── dicom_convert.py     # JPEG -> DICOM Secondary Capture
│   ├── xai_panel.py         # on-demand XAI multi-method panel
│   └── run_api.py           # API launcher (fixed port 8085)
├── frontend/                # NiceGUI dashboard (pages/, layout, API client)
├── device_simulator/        # simulated cervical imaging device (IoHT)
├── data/
│   ├── demo/                # 12 de-identified IARC demo images + README
│   └── roi_auto/            # their precomputed ROI masks
├── docs/                    # architecture, FHIR mapping, model card, privacy, evaluation report
├── tests/                   # inference smoke test and three-level system evaluation
├── scripts/                 # icon generation and Windows shortcut helpers
├── assets/                  # application icons
├── outputs/                 # generated overlays/panels (git-ignored) and evaluation_report.json
├── iniciar.bat, "Cervix-VIA AI.vbs"   # Windows launchers
└── requirements.txt
```

## Installation

Requirements: Python 3.14, and ideally an NVIDIA GPU (CPU works, just slower).
Developed and tested on Windows 10; the Python code is not Windows-specific,
but the launchers (`.bat`, `.vbs`, `.ps1`) are, and other platforms were not tested.

```bash
git clone https://github.com/ueldomiguel-coder/cervix-via-ai.git
cd cervix-via-ai
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` elsewhere
pip install -r requirements.txt
```

`requirements.txt` pins the versions this project was verified with
(including a CUDA 12.8 build of PyTorch). On a machine without an NVIDIA GPU,
install the CPU wheels of `torch` / `torchvision` instead; the code falls back
to CPU automatically.

### Model checkpoint

The weights (about 69 MB) are **not stored in this repository**. Place the
frozen baseline checkpoint at:

```
ai/checkpoints/best_model_2026-09-07_1939.pt
```

Its origin, training configuration and caveats are documented in
[`ai/vendor/PROVENANCE.md`](ai/vendor/PROVENANCE.md) and
[`docs/model-card.md`](docs/model-card.md). Without it, the API cannot
classify images.

## Running

Start the API (fixed port 8085; fails with a clear error if the port is taken):

```bash
python -m app.run_api
```

In a second terminal, start the dashboard:

```bash
python -m frontend.app           # native desktop window (default)
```

For a browser tab instead of a native window, set `APP_NATIVE=0`
(PowerShell: `$env:APP_NATIVE = "0"`), then open http://localhost:8080.

On Windows, `iniciar.bat` (or `Cervix-VIA AI.vbs`, which runs it hidden)
starts both processes, and `scripts\create_desktop_shortcut.ps1` creates a
desktop shortcut.

| Variable | Default | Purpose |
|---|---|---|
| `API_PORT` | `8085` | API port (exclusive, no fallback) |
| `DASHBOARD_PORT` | `8080` | Dashboard port in browser mode |
| `APP_NATIVE` | `1` | `0` / `false` opens the dashboard in the browser |
| `CERVIX_VIA_API_URL` | read from `.runtime/api_port.txt` | Override the API address used by the dashboard |
| `STORAGE_SECRET` | `cervix-via-ai-dev` | NiceGUI session secret. The default is a development placeholder: set your own for anything beyond local use. |

## Usage examples

Interactive API docs: http://127.0.0.1:8085/docs

```bash
curl http://127.0.0.1:8085/health
curl http://127.0.0.1:8085/demo-images
curl -X POST http://127.0.0.1:8085/predict -H "Content-Type: application/json" -d "{\"image_id\":\"AAFQ5\"}"
curl http://127.0.0.1:8085/fhir/examinations/<exam_id>
curl http://127.0.0.1:8085/dicom/AAFQ5/tags
```

Simulate the imaging device (API must be running):

```bash
python device_simulator/simulator.py                    # one random capture
python device_simulator/simulator.py --image-id AAFQ5   # a specific image
python device_simulator/simulator.py --all              # every demo image, narrated
```

Tests:

```bash
python tests/test_inference_smoke.py   # real checkpoint on the 12 demo images (needs the checkpoint)
python tests/evaluate_system.py        # three-tier evaluation against a running API; writes docs/evaluation-report.md
```

`evaluate_system.py` creates new examinations in the local database.

## Model and data

- **Dataset:** IARC Cervical Cancer Image Bank, VIA subset (after acetic
  acid): 293 images from 196 cases (172 negative / low-grade, 121 high-grade
  or cancer). The label is the dataset's expert *provisional diagnosis*, an
  impression and not histopathology-confirmed for every case.
- **Demo set:** 12 de-identified images (6 high-grade, 6 negative), each
  checked end to end against its ground truth. See
  [`data/demo/README.md`](data/demo/README.md).
- **Measured performance** (frozen checkpoint, held-out test split, case
  level, n = 30 cases, 11 positive): ROC-AUC 0.861, average precision 0.835;
  at threshold 0.38, sensitivity 0.909 (95% CI 0.587–0.998) and specificity
  0.579 (95% CI 0.335–0.797). The intervals are wide: this is a feasibility
  signal, not a validated clinical performance claim. Details in
  [`docs/model-card.md`](docs/model-card.md).

## Limitations

- Small dataset; binary classification only; no prospective or multicenter validation.
- Labels are provisional impressions, not confirmed histopathology.
- The checkpoint was trained on ROI-cropped images and only works with a
  precomputed ROI mask per image, so it cannot yet classify an arbitrary new
  photo end to end (details in `ai/vendor/PROVENANCE.md`).
- The imaging device is simulated: images come from the IARC bank, not from
  live hardware, and domain shift to real devices is untested.
- Explainability maps are interpretation aids, not causal proof; the
  acetowhite signal is present in most VIA images regardless of pathology.
- FHIR codes (LOINC / SNOMED CT) were cross-checked against public sources
  but not run through an official FHIR validator or terminology server, and
  integration with real hospital EMR systems is untested.
- No authentication, access control, audit log or encryption at rest
  (see [`docs/privacy.md`](docs/privacy.md)); not suitable for real patient data.
- Single model, single checkpoint: no versioning, redundancy or drift monitoring.

## Privacy and ethics

The images are real, de-identified photographs from a public research
dataset, identified only by the dataset's own pseudonymous ids. No new
patient was imaged for this project. **Never add real patient data to this
repository**: `.gitignore` only allows the 12 registered demo images and
ignores local databases, logs and generated outputs. LGPD / HIPAA
considerations are discussed in [`docs/privacy.md`](docs/privacy.md).

## License and third-party material

No open-source license has been chosen yet, so all rights are reserved by the
authors until one is added. The demo images come from the IARC Cervical
Cancer Image Bank and remain subject to its own terms of use. `ai/vendor/`
contains a copy of code from the authors' dissertation project, included for
this course prototype (see `ai/vendor/PROVENANCE.md`).

## Contributing

This is a course project maintained by its team. If it is opened to others:
fork, create a branch, keep the non-diagnostic disclaimers intact, do not add
real patient data, and run `python tests/test_inference_smoke.py` before
opening a pull request.

## Acknowledgements

Course "Applied Computing in Healthcare", Unisinos Postgraduate Program in
Applied Computing, and the IARC for the Cervical Cancer Image Bank.
