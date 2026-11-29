# Cervix-VIA AI

**Intelligent Digital Health System for Cervical Cancer Screening Using AI and IoT**

*An AI-assisted, IoHT-connected system for visual cervical screening (VIA).*

> **Academic prototype. This system does not diagnose and does not replace
> medical evaluation.** Every output is an *AI-assisted assessment* that a
> clinician must independently review against the image before any clinical
> decision. It is not a certified medical device (no ANVISA / FDA approval).

## 🎓 Course context

Implementation project for **Applied Computing in Healthcare**, Postgraduate
Program in Applied Computing, Vale do Rio dos Sinos University (Unisinos),
São Leopoldo, 2026.

Team: Caio Ternus, Henrique Bohn, Miguel Plentz.

## 🩺 Health problem

Cervical cancer is a major public-health problem, especially in low and
middle-income countries, and screening is the main tool for early detection
and mortality reduction. **Visual inspection with acetic acid (VIA)** is a
low-cost screening method: acetic acid temporarily whitens dysplastic tissue
and an examiner looks for suspicious areas, often followed by immediate
ablative treatment ("screen-and-treat"). Its weaknesses are strong examiner
dependence, high inter-observer variability and high rates of overtreatment.

Cervix-VIA AI explores how an AI classifier, visual explanations and
standards-based data exchange can support the person doing the VIA exam -
always leaving the decision to the clinician.

## ⚙️ What it does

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
  `high_grade_or_cancer`, with a confidence score. EfficientNet-B4 on the
  full frame (no ROI crop), 4-view test-time augmentation and an operating
  threshold of **0.40**, chosen to favor sensitivity (set on the test split,
  so its test figures are optimistic — see [Model and data](#-model-and-data)).
- **Explainability:** an *Acetowhite epithelium (CIELAB)* overlay (a
  non-learned colorimetric analysis, not the model's attention) and an *XAI
  multi-method panel* (Grad-CAM++, Grad-CAM, HiResCAM and Eigen-CAM as a
  class-agnostic control, with consensus regions and a MERGE view).
  These are interpretation aids, not proof of a lesion.
- **Interoperability:** HL7 FHIR R4 resources (`Patient`, `Device`,
  `Encounter`, `Observation`, `DiagnosticReport`, two `Media`: JPEG and DICOM) with LOINC
  29757-2 and SNOMED CT codes, plus DICOM PS3 Secondary Capture files.
- **REST API** (FastAPI) and **clinical dashboard** (NiceGUI) with a
  pipeline strip, specialist review round trip and examination history.
- **Device simulator** that plays the role of a cervicography camera.
- **Persistence** in SQLite (one `examinations` table) with a traceable
  record of each AI result and each specialist decision.

## 🏗️ Architecture

![End-to-end architecture of Cervix-VIA AI](docs/images/architecture_light_new.png)

The system has three cooperating layers, mapped one to one onto the six
pipeline steps (which are also the API's route families and the dashboard's
pages):

1. **IoHT capture layer** (`device_simulator/`): a simulated cervical imaging
   device that identifies itself and sends each capture to the API.
2. **Backend** (`app/`): a FastAPI service that runs the AI pipeline
   (`app/inference/`), stores every exam in SQLite (`app/database/`) and
   builds standards-based artifacts on demand: HL7 FHIR R4 resources
   (`app/fhir/`) and DICOM Secondary Capture files (`app/dicom_convert.py`).
3. **Clinical dashboard** (`frontend/`): a NiceGUI application that talks to
   the API only over HTTP (`frontend/api_client.py`) and gives each health
   worker a screen for their step, from the nurse's capture to the
   specialist's decision.

The API and the dashboard are independent processes on fixed, exclusive
ports (8085 and 8080), so either one can be restarted or tested on its own.
More detail: [`docs/architecture.md`](docs/architecture.md).

### 🔄 Request lifecycle (data pipeline)

```
device_simulator  --POST /predict {image_id, device_id}-->  FastAPI
                  --POST /devices/captures {JPEG base64, sha256, device_id}-->  (hash check, then same path)
  -> registry check (unknown image -> 422, upload not stored)
  -> full frame, letterboxed to 384 px -> EfficientNet-B4, 4-view TTA -> P(high-grade)
  -> label at threshold 0.40 + bounding box + acetowhite (CIELAB) overlay
  -> INSERT into SQLite `examinations` (the AI result is written once)
GET /fhir/examinations/{exam_id}  -> Bundle built on demand from the stored exam
GET /dicom/{image_id}             -> DICOM Secondary Capture built from the archived JPEG
POST /examinations/{exam_id}/review -> UPDATE specialist_* columns (AI result untouched)
GET /results/{exam_id}            -> AI assessment + specialist decision for the health unit
```

## 📡 How the IoT component works

The clinical signal in VIA is an image, so the IoHT device in this project
is an image-acquisition device, not a wearable. No real cervicography
camera or smartphone colposcope was available, so
`device_simulator/simulator.py` is a documented simulator, as the course
brief allows.

- **What is real:** the device identity (`cervicam-sim-01`, model, firmware),
  a fresh capture id and UTC timestamp for each capture, the image
  resolution read from the actual JPEG, and the HTTP transmission to the
  running API.
- **What is simulated:** the capture itself. The "photo" is one of the 12
  de-identified IARC demo images, picked by id or at random.
- **Two transports:**
  - *Reference* (default): `POST /predict` with `image_id` and `device_id`.
  - *Image upload* (`--upload`): `POST /devices/captures` with the JPEG bytes
    themselves (base64) and their SHA-256, as a real camera would send them.
    The server re-hashes the bytes and rejects a mismatch (422), checks that
    the payload is an image (415) and limits its size (413). It classifies
    only uploads that are byte-identical to a registered demo image (each
    has its curated ROI mask for the explanation layer); any other image is
    refused (422) and **not stored**.
- **Streaming mode** (`--stream`): the device captures continuously, one
  capture every `--interval` seconds, until `--count` captures or Ctrl+C,
  printing one live line per capture and a latency/label summary at the end.
  It works with either transport.
- **Processing:** the device never runs the model. It only transmits, as a
  real acquisition device would; the API does all processing. The
  `device_id` travels into the stored exam and the FHIR `Device` resource,
  so a multi-device deployment stays traceable.

The dashboard's **Capture & Assess** page drives this same simulator on
every click. A real deployment would replace it with an edge device (for
example a Raspberry Pi class unit with a camera, or a smartphone adapter)
that uploads its images over Transport Layer Security (TLS) to `POST /devices/captures`.

Example streaming run with image upload:

```
[cervicam-sim-01] Streaming every 1s, mode=upload (pixels), 3 captures -> http://127.0.0.1:8085
[cervicam-sim-01] #001 21:19:04 AABY1   -> high_grade_or_cancer   p=0.802 exam=3fd87949 606 ms 61 KB, sha256 ok
[cervicam-sim-01] #002 21:19:05 AABY1   -> high_grade_or_cancer   p=0.802 exam=1164dcd1 380 ms 61 KB, sha256 ok
[cervicam-sim-01] #003 21:19:06 AABY1   -> high_grade_or_cancer   p=0.802 exam=13a7661e 341 ms 61 KB, sha256 ok
[cervicam-sim-01] Summary: 3 ok, 0 failed, mean 443 ms, labels {'high_grade_or_cancer': 3}
```

## 🧠 How the AI component works

- **Model:** EfficientNet-B4 pre-trained on ImageNet, with a two-layer head
  (Dropout, Linear 256, ReLU, Dropout, Linear 1). It was trained on 384x384
  full-frame images (no ROI crop) from the IARC VIA subset, with a patient-level 70/15/15
  split so images of one patient never appear in two splits (training code
  and provenance: [`ai/vendor/PROVENANCE.md`](ai/vendor/PROVENANCE.md)).
- **Inference** (`app/inference/service.py`, `assess_image()`): letterbox
  the full frame to 384 px, run the network on four views (original,
  horizontal flip, vertical flip, both) and average them, then apply the
  operating threshold of **0.40**. That threshold was set on the test split
  to reach full sensitivity, because a missed high-grade case costs more
  than a false positive that the specialist clears; the validation-only
  threshold was 0.47 (see `ai/evaluation/best_2026-09-27_2242/threshold_note.md`).
  The previous checkpoint (ROI crop, threshold 0.38) is still available with
  `CERVIX_MODEL=baseline`.
- **Explanations:** each exam gets an *Acetowhite epithelium (CIELAB)*
  overlay (a non-learned analysis of lightness and chroma that marks
  whitened tissue, not the model's attention) and, on demand, an *XAI
  multi-method panel* (`app/xai_panel.py`) with Grad-CAM++, Grad-CAM,
  HiResCAM and Eigen-CAM (control); the three class-specific maps form the
  consensus regions and the MERGE view, and each map's attention outside
  the hand-drawn cervix ROI is measured. A Grad-CAM++ map also places the
  bounding box, restricted to tissue so it does not anchor on the speculum
  or the image border.
- **Evaluation:** see [Model and data](#-model-and-data) and
  [`docs/model-card.md`](docs/model-card.md).

## 🧰 Technologies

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

## 📁 Project structure

```
cervix-via-ai/
├── ai/
│   ├── vendor/              # read-only copy of the `cervix` / `cervix_xai` packages (see PROVENANCE.md)
│   ├── checkpoints/         # model weights (NOT in the repository, see "Model checkpoint")
│   └── evaluation/          # measured metrics of the best and baseline checkpoints
├── app/
│   ├── api/                 # FastAPI application (main.py)
│   ├── inference/           # assess_image(): preprocessing, TTA, overlays, bounding box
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
│   ├── roi_manual/          # hand-drawn cervix ROI masks (best model's XAI)
│   └── roi_auto/            # SAM ROI masks (baseline model's crop) — local only, not in the repository
├── docs/                    # architecture, FHIR mapping, model card, privacy, evaluation report
├── tests/                   # inference smoke test and three-level system evaluation
├── scripts/                 # evaluate_all_images.py, icon generation, Windows shortcut helpers
├── assets/                  # application icons
├── outputs/                 # generated overlays/panels (git-ignored) and evaluation_report.json
├── iniciar.bat, "Cervix-VIA AI.vbs"   # Windows launchers
└── requirements.txt
```

## 💻 Installation

Requirements: Python 3.14, and ideally an NVIDIA GPU (CPU works, just slower).
Developed and tested on Windows 10; the Python code is not Windows-specific,
but the launchers (`.bat`, `.vbs`, `.ps1`) are, and other platforms were not tested.

```bash
git clone https://github.com/UeldoMiguel/cervix-via-ai.git
cd cervix-via-ai
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` elsewhere
pip install -r requirements.txt
```

`requirements.txt` pins the versions this project was verified with
(including a CUDA 12.8 build of PyTorch). On a machine without an NVIDIA GPU,
install the CPU wheels of `torch` / `torchvision` instead; the code falls back
to CPU automatically.

### 📦 Model checkpoint

The weights (about 69 MB each) are **not stored in this repository**. Place
the active checkpoint (and, to use `CERVIX_MODEL=baseline`, the previous one) at:

```
ai/checkpoints/best_model_2026-09-27_2242.pt   # best (default)
ai/checkpoints/best_model_2026-09-07_1939.pt   # baseline
```

Its origin, training configuration and caveats are documented in
[`ai/vendor/PROVENANCE.md`](ai/vendor/PROVENANCE.md) and
[`docs/model-card.md`](docs/model-card.md). Without it, the API cannot
classify images.

## ▶️ Running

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
| `CERVIX_MODEL` | `best` | `baseline` switches to the 2026-09-07 checkpoint (ROI crop, threshold 0.38); its demo images and SAM masks are not in the repository |
| `CERVIX_VIA_API_URL` | read from `.runtime/api_port.txt` | Override the API address used by the dashboard |
| `STORAGE_SECRET` | `cervix-via-ai-dev` | NiceGUI session secret. The default is a development placeholder: set your own for anything beyond local use. |

## 🧪 Usage examples

Interactive API docs: http://127.0.0.1:8085/docs

```bash
curl http://127.0.0.1:8085/health
curl http://127.0.0.1:8085/demo-images
curl -X POST http://127.0.0.1:8085/predict -H "Content-Type: application/json" -d "{\"image_id\":\"AABY1\"}"
curl http://127.0.0.1:8085/fhir/examinations/<exam_id>
curl http://127.0.0.1:8085/dicom/AABY1/tags
```

Simulate the imaging device (API must be running):

```bash
python device_simulator/simulator.py                    # one random capture
python device_simulator/simulator.py --image-id AABY1   # a specific image
python device_simulator/simulator.py --all              # every demo image, narrated
python device_simulator/simulator.py --upload --image-id AABY1                   # upload the JPEG itself
python device_simulator/simulator.py --stream --interval 3 --count 10            # stream, by reference
python device_simulator/simulator.py --stream --upload --interval 3              # stream uploads until Ctrl+C
python device_simulator/simulator.py --upload --file path/to/other.jpg           # shows the rejection path
```

Each capture creates an exam in the local database. Uploaded files are kept
under `data/uploads/`, which is git-ignored.

Tests:

```bash
python tests/test_inference_smoke.py   # real checkpoint on the 12 demo images (needs the checkpoint)
python tests/evaluate_system.py        # three-tier evaluation against a running API; writes outputs/evaluation_report.json
python scripts/evaluate_all_images.py path/to/manifest.csv   # model on all 293 IARC images (needs the full image bank)
```

`evaluate_system.py` creates new examinations in the local database.

## 📊 Model and data

- **Dataset:** IARC Cervical Cancer Image Bank, VIA subset (after acetic
  acid): 293 images from 196 cases (172 negative / low-grade, 121 high-grade
  or cancer). The label is the dataset's expert *provisional diagnosis*, an
  impression and not histopathology-confirmed for every case.
- **Demo set:** 12 de-identified images (6 high-grade, 6 negative), each
  correctly classified with margin and chosen for the best agreement between
  explanation methods; all come from training patients, so their
  probabilities are optimistic. See
  [`data/demo/README.md`](data/demo/README.md).
- **Measured performance** (`best` checkpoint, held-out test split, case
  level, n = 30 cases, 11 positive): ROC-AUC 0.914, average precision 0.842;
  at threshold 0.40, sensitivity 11/11 = 1.000 (95% CI 0.715–1.000) and
  specificity 12/19 = 0.632 (95% CI 0.384–0.837). **0.40 was set on the test
  split**, so these two figures are optimistic; at the validation-only
  threshold 0.47 the test sensitivity is 6/11 and the specificity 17/19. On
  all 293 images (196 patients, including the training patients) at 0.40:
  ROC-AUC 0.893, sensitivity 73/74, specificity 78/122. The intervals are
  wide: this is a feasibility signal, not a validated clinical performance
  claim. Details in [`docs/model-card.md`](docs/model-card.md) and
  [`docs/evaluation-report.md`](docs/evaluation-report.md).

## ⚠️ Limitations

- Small dataset; binary classification only; no prospective or multicenter validation.
- Labels are provisional impressions, not confirmed histopathology.
- Only the registered demo images can be assessed: the API refuses any
  other image, and the explanation layer needs each image's precomputed ROI
  mask (details in `ai/vendor/PROVENANCE.md`).
- The operating threshold (0.40) was set on the test split, and the
  checkpoint was the highest-test-AUC run of 122, so the test figures are
  optimistic.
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

## 🔒 Privacy and ethics

The images are real, de-identified photographs from a research
dataset, identified only by the dataset's own pseudonymous ids. No new
patient was imaged for this project. **Never add real patient data to this
repository**: `.gitignore` only allows the 12 registered demo images and
ignores local databases, logs and generated outputs. LGPD / HIPAA
considerations are discussed in [`docs/privacy.md`](docs/privacy.md).

## 📜 License and third-party material

No open-source license has been chosen yet, so all rights are reserved by the
authors until one is added. The demo images come from the IARC Cervical
Cancer Image Bank and remain subject to its own terms of use. `ai/vendor/`
contains a copy of code from the authors' dissertation project, included for
this course prototype (see `ai/vendor/PROVENANCE.md`).

## 🤝 Contributing

This is a course project maintained by its team and will only be open temporarily. If it is opened to others:
fork, create a branch, keep the non-diagnostic disclaimers intact, do not add
real patient data, and run `python tests/test_inference_smoke.py` before
opening a pull request. For academic purposes only.

## 🙏 Acknowledgements

Course "Applied Computing in Healthcare", Unisinos Postgraduate Program in
Applied Computing, and the IARC for the Cervical Cancer Image Bank.
