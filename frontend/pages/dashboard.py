"""Capture & Assess (`/capture`): the point-of-care consultation step —
capture a cervical image with the imaging device and immediately run the AI
assessment end to end — image, heatmap, classification, confidence,
findings, exam metadata, and the generated FHIR resource, all on one screen.

Moved off `/` to make room for the launcher Home screen (`pages/home.py`),
a card-grid `/` in front of the individual feature pages. Absorbed the former
`telemedicine.py` page: both screens triggered the same DEVICE -> API -> AI
flow, so keeping them separate was duplication, not two different steps —
the imaging-device card and consultation framing that page added now live
here, and `/telemedicine` no longer exists.
"""
from __future__ import annotations

import asyncio
import json

from nicegui import ui

from device_simulator import CervicalImagingDeviceSimulator, DeviceProfile

from .. import api_client, pipeline_state
from ..config import DEVICE_CAMERA_IMAGE, LABEL_COLOR, api_base_url
from ..layout import disclaimer_banner, montar_layout, next_page_button
from ..widgets import footnote_refs, open_lightbox, pipeline_strip, pipeline_tag, privacy_note, local_time

#: The last capture run this session, module-level (not a local variable
#: inside `page()`) for the same reason `pipeline_state.py` and
#: `transmission.py`'s own `_LOG` are: NiceGUI reruns `page()` from scratch
#: on every visit, so a plain local would forget the result the moment you
#: navigate away and back. In-memory only, this process's lifetime — same
#: scope as everything else `pipeline_state.py` tracks.
#: `next_index` is the demo-image dropdown's own memory: without it, the
#: dropdown defaults to the same first image every time `page()` reruns
#: (every navigation), so a user who just clicks "Simulate Capture" without
#: touching the dropdown would keep re-capturing that one image, and every
#: screen downstream (Data Acquisition, DICOM, Transmission, Evaluation,
#: Results) would keep showing that same photo run after run. Advancing it
#: after each successful capture cycles the default through the library
#: instead — deliberately picking the same image back out of the dropdown
#: to intentionally re-capture it (a legitimate, traceable action per
#: history.py's own docstring) still works, this only changes what happens
#: when nobody bothers to choose.
_STATE: dict = {"last": None, "next_index": 0}


def clear_last_capture() -> None:
    """Settings' own "Reset" and "New capture" buttons call this alongside
    api_client.reset_examinations(), pipeline_state.reset(),
    transmission.clear_log() and dicom.clear_conversions(), so this
    screen's own "last capture" doesn't keep showing an exam whose
    underlying record was just deleted."""
    _STATE["last"] = None
    _STATE["next_index"] = 0


@ui.page("/capture")
def page() -> None:
    with montar_layout("/capture", show_pipeline_strip=False, show_next_button=False):
        @ui.refreshable
        def pipeline_flow() -> None:
            """Live view of the shared `pipeline_state` (widgets.py) — the
            same strip other pages show a static snapshot of, but refreshed
            here on every stage change since this is the one page that
            actually drives it. Placed first, at the very top of the page,
            same position every other page's static copy takes."""
            pipeline_strip()

        with ui.element("div").classes("cva-pipeline-sticky w-full"):
            pipeline_flow()

        ui.label("Capture & Assess").classes("text-2xl font-bold")
        pipeline_tag("Step 1 of 6 — Capture")
        ui.label(
            "Point-of-care step of the VIA screening visit: a nurse "
            "examines the patient after acetic acid and captures an image "
            "with the imaging device. The capture event is simulated here "
            "— no live camera/hardware — see device_simulator/simulator.py "
            "for exactly what is real (device identity, timestamp, "
            "resolution, HTTP transmission) versus simulated (the capture "
            "process itself: no live video feed, no physical sensor). The "
            "image served is not simulated — it's a real cervical "
            "photograph from the public IARC Cervical Cancer Image Bank, "
            "drawn from a frozen, de-identified demo library rather than a "
            "live capture. Capturing "
            "immediately runs the whole DEVICE → API → AI → FHIR chain, "
            "shown live below. This is this project's IoHT component — the "
            "same sensor → transport → ingestion role a wearable would "
            "play, carrying an image instead of a vitals stream; the real "
            "hardware equivalent is a cervicography camera or a "
            "smartphone-attached colposcopy adapter, the low-resource-"
            "setting device this whole pathway is designed around."
        ).classes("text-sm text-grey-6")
        disclaimer_banner()
        privacy_note(
            "Privacy (LGPD/HIPAA): the image behind every capture here is "
            "sensitive personal data (\"dado pessoal sensível\", LGPD Art. "
            "5, II, and Art. 11 [1]) and protected health information under "
            "HIPAA when linked to an individual [2] "
            "— a real, de-identified photograph of a real patient from the "
            "public IARC dataset, not a synthetic image. This demo never "
            "images a new real patient: it replays the same frozen, "
            "pseudonymous IARC cases every time rather than capturing a "
            "live one. See docs/privacy.md."
        )
        footnote_refs([
            "Brasil. Lei nº 13.709, de 14 de agosto de 2018 (Lei Geral de "
            "Proteção de Dados Pessoais — LGPD). Diário Oficial da União.",
            "U.S. Department of Health and Human Services (2002). "
            "Standards for Privacy of Individually Identifiable Health "
            "Information (HIPAA Privacy Rule), 45 C.F.R. Parts 160 and 164.",
        ])

        with ui.row().classes("w-full gap-4 flex-wrap items-start"):
            with ui.card().classes("cva-card p-4 items-center"):
                ui.label("Cervical imaging device").classes("font-semibold self-start")
                if DEVICE_CAMERA_IMAGE.exists():
                    ui.image(str(DEVICE_CAMERA_IMAGE)).classes("w-40")
                ui.label("Cervicography-class imaging device").classes(
                    "text-xs text-grey-6 text-center"
                )

            with ui.card().classes("cva-card flex-1 min-w-[380px] p-4"):
                ui.label("1. Simulate a capture").classes("text-lg font-semibold")
                ui.label(
                    "Triggers the Cervical Imaging Device Simulator, which "
                    "captures one image and sends it to the API — the same "
                    "DEVICE → API → AI → FHIR flow a real device would."
                ).classes("text-sm text-grey-6")

                images = api_client.demo_images()
                options = {img["image_id"]: f'{img["image_id"]} — {img["role"]}' for img in images}
                image_ids = list(options.keys())
                # While a result is on screen, the dropdown shows THAT image,
                # so the list and the result below never disagree; with no
                # result yet, it starts at the rotating default.
                _last = _STATE["last"]
                _last_id = _last["capture"]["image_id"] if _last else None
                default_id = (
                    _last_id if _last_id in options
                    else image_ids[_STATE["next_index"] % len(image_ids)]
                )

                with ui.row().classes("items-center gap-3 flex-wrap"):
                    selected = ui.select(options, value=default_id, label="Demo image").classes("w-96")
                    run_button = ui.button("Simulate Capture & Run AI Assessment", icon="camera_alt")

        results_area = ui.column().classes("w-full gap-4")

        @ui.refreshable
        def render_results() -> None:
            results_area.clear()
            record = _STATE["last"]
            if record is None:
                with results_area:
                    ui.label("No examination run yet in this session.").classes("text-grey-6 italic")
                return

            capture = record["capture"]
            if selected.value != capture["image_id"]:
                # A different image was picked but not run yet: hide the old
                # result instead of showing it under the new selection.
                with results_area:
                    ui.label(
                        f"{selected.value} selected — press \"Simulate Capture & "
                        "Run AI Assessment\" to run it."
                    ).classes("text-grey-6 italic")
                return
            result = record["result"]
            label = result["label"]
            color = LABEL_COLOR.get(label, "#666")

            with results_area:
                # Captured image and acetowhite overlay side by side, same
                # size (both 800x600, so 4:3 + cover crops nothing) and
                # same card height; the XAI panel gets the full width below.
                with ui.row().classes("w-full gap-4 items-stretch flex-wrap"):
                    with ui.card().classes("cva-card p-3 flex-1 min-w-[300px]"):
                        ui.label("Captured image").classes("font-semibold text-sm")
                        ui.image(api_client.image_url(capture["image_id"])).classes(
                            "w-full self-stretch aspect-[4/3] rounded cursor-pointer"
                        ).props("fit=cover").on(
                            "click", lambda u=api_client.image_url(capture["image_id"]): open_lightbox(u)
                        ).tooltip("Click to view enlarged")
                        ui.label(
                            f'{capture["image_id"]} — the frame received from the '
                            "imaging device, as stored in the exam record and "
                            "attached to the FHIR Media resource."
                        ).classes("text-xs text-grey-6 italic mt-1")
                    with ui.card().classes("cva-card p-3 flex-1 min-w-[300px]"):
                        ui.label("Acetowhite epithelium (CIELAB)").classes("font-semibold text-sm")
                        ui.image(api_client.gradcam_url(capture["image_id"])).classes(
                            "w-full self-stretch aspect-[4/3] rounded cursor-pointer"
                        ).props("fit=cover").on(
                            "click", lambda u=api_client.gradcam_url(capture["image_id"]): open_lightbox(u)
                        ).tooltip("Click to view enlarged")
                        ui.label(
                            "Acetowhite epithelium (CIELAB) — an independent, "
                            "non-learned colorimetric analysis (L*/C* in "
                            "CIELAB), not the model's own attention map. "
                            "Marks where tissue looks opaque/whitened after "
                            "acetic acid; every VIA image whitens to some "
                            "degree, so presence alone does not indicate "
                            "severity — see ai/vendor/cervix_xai/acetowhite.py."
                        ).classes("text-xs text-grey-6 italic mt-1")
                with ui.card().classes("cva-card p-3 w-full"):
                        ui.label("XAI multi-method panel").classes("font-semibold text-sm")
                        ui.image(api_client.xai_panel_url(capture["image_id"])).classes(
                            "w-full self-stretch rounded cursor-pointer"
                        ).props("fit=contain").on(
                            "click", lambda u=api_client.xai_panel_url(capture["image_id"]): open_lightbox(u)
                        ).tooltip("Click to view enlarged")
                        ui.label(
                            "Grad-CAM++, Grad-CAM, HiResCAM and Eigen-CAM "
                            "(class-agnostic control) run independently; the three "
                            "class-specific methods form the consensus region and "
                            "MERGE, plus the acetowhite overlap — the same tool used to "
                            "pick the demo images with the strongest cross-method "
                            "agreement (see data/demo/README.md). Runs on the full "
                            "frame + its hand-drawn ROI mask (used only to measure "
                            "attention outside the cervix). The default model "
                            "classifies that same full frame, so P(high-grade) matches; "
                            "only the baseline model (ROI-cropped input) can read "
                            "slightly differently."
                        ).classes("text-xs text-grey-6 italic mt-1")

                with ui.card().classes("cva-card w-full p-4"):
                    ui.label("2. AI-assisted assessment").classes("text-lg font-semibold")
                    with ui.row().classes("items-center gap-4 flex-wrap"):
                        ui.badge(result["ai_classification"]).style(
                            f"background:{color}!important;color:white!important;font-size:1rem;padding:8px 14px"
                        )
                        with ui.column().classes("gap-0"):
                            ui.label("Model confidence").classes("text-xs text-grey-6 uppercase")
                            ui.label(f'{result["model_confidence"]:.1%}').classes("text-2xl font-bold")
                        with ui.column().classes("gap-0"):
                            ui.label("Decision threshold").classes("text-xs text-grey-6 uppercase")
                            ui.label(f'{result["threshold"]:.2f}').classes("text-2xl font-bold")
                        with ui.column().classes("gap-0"):
                            ui.label("Region (bounding box)").classes("text-xs text-grey-6 uppercase")
                            ui.label(str(result["region"])).classes("text-lg")
                    ui.label(f'Recommendation: {result["recommendation"]}').classes("text-base mt-2")
                    ui.label(
                        "Next: Data Acquisition (archive) -> DICOM Conversion "
                        "-> Transmission (REST/FHIR) -> Specialist Evaluation "
                        "-> Results."
                    ).classes("text-xs text-grey-6 mt-1")
                    ui.button(
                        "Go to Specialist Evaluation", icon="fact_check",
                        on_click=lambda: ui.navigate.to("/evaluation"),
                    ).props("flat dense color=primary")

                with ui.card().classes("cva-card w-full p-4"):
                    ui.label("3. Exam / device / patient metadata").classes("text-lg font-semibold")
                    with ui.grid(columns=2).classes("gap-x-8 gap-y-1 text-sm"):
                        for key, value in [
                            ("Exam id", result["exam_id"]),
                            ("Patient id (pseudonymous)", capture["patient_ref"]),
                            ("Device id", capture["device_id"]),
                            ("Captured at (local time)", local_time(capture["captured_at"], seconds=True)),
                            ("Image type", capture["image_type"]),
                            ("Resolution (raw capture)", capture["resolution"]),
                            ("Model version", result["model_version"]),
                        ]:
                            ui.label(key).classes("text-grey-6")
                            ui.label(str(value))

                next_page_button("/capture")

                with ui.card().classes("cva-card w-full p-4"):
                    ui.label("4. Generated FHIR resources").classes("text-lg font-semibold")
                    ui.label(
                        "Patient, Device, Encounter, Observation, DiagnosticReport "
                        "and two Media resources (the original JPEG and its DICOM "
                        "Secondary Capture) — fetched live from GET "
                        "/fhir/examinations/{exam_id}."
                    ).classes("text-sm text-grey-6")
                    bundle = api_client.fhir_examination_bundle(result["exam_id"])
                    with ui.expansion("Show FHIR Bundle JSON", icon="description").classes("w-full"):
                        ui.code(json.dumps(bundle, indent=2), language="json").classes("w-full")

        render_results()
        selected.on_value_change(lambda _: render_results.refresh())

        async def on_run() -> None:
            run_button.props("loading")
            try:
                simulator = CervicalImagingDeviceSimulator(
                    DeviceProfile(device_id="cervicam-sim-dashboard"),
                    api_url=api_base_url(),
                )
                # Reset stages 0-5 first so a second capture in the same
                # session visibly re-animates the header boxes (unstarted ->
                # spinner -> green) instead of them just sitting green from
                # the previous run the whole time — see
                # pipeline_state.unmark_green's own docstring.
                pipeline_state.unmark_green(*range(pipeline_state.FHIR_STAGE + 1))
                pipeline_flow.refresh()

                # Only animates Capture -> FHIR resource generation — this
                # run's own stages. Data Acquisition and DICOM Conversion
                # are separate actions on their own pages (see
                # pipeline_state.py) and don't turn green just because a
                # capture happened.
                for i in range(pipeline_state.FHIR_STAGE + 1):
                    pipeline_state.set_stage(i, spinning=True)
                    pipeline_flow.refresh()
                    await asyncio.sleep(0.5)
                    pipeline_state.set_stage(i, spinning=False)
                    pipeline_flow.refresh()

                record = simulator.run_one(selected.value, narrate=False)
                _STATE["last"] = record
                # Advance the dropdown's own default for next time — see
                # _STATE's docstring for why: leaves manual re-selection
                # free to intentionally repeat an image, only changes what
                # the un-touched default does.
                _STATE["next_index"] = (image_ids.index(selected.value) + 1) % len(image_ids)

                pipeline_state.mark_green(*range(pipeline_state.FHIR_STAGE + 1))
                pipeline_flow.refresh()
                render_results.refresh()
                ui.notify(
                    f'Assessment complete: {record["result"]["ai_classification"]}',
                    type="positive",
                )
            except Exception as exc:  # noqa: BLE001
                ui.notify(f"Request failed: {exc}", type="negative")
            finally:
                run_button.props(remove="loading")

        run_button.on_click(on_run)
