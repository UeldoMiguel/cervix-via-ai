"""DICOM Conversion (`/dicom`) — converts an archive JPEG (Data Acquisition,
step 2) into a real DICOM file, on demand, in front of the user.

The conversion itself runs in the API (`app/dicom_convert.py`, behind
`GET /dicom/{image_id}` + `/tags` + `/preview`), not here — this page is a
thin HTTP client, same as every other screen (`api_client`'s own docstring:
"the UI process never imports the model, the database, or the FHIR builders
directly"). An earlier version ran `pydicom` inside this NiceGUI process,
which was the one exception to that rule; moving it into the API also means
the DICOM Secondary Capture it produces is now attached to the exam's FHIR
Bundle as a second `Media` resource (`app/fhir/builders.py`) — DICOM is part
of what Transmission actually sends, not only a standalone demo here.

Honesty note: this project's images are stored and served as plain JPEG
(see `transmission.py`'s own imaging-format note and
`app/fhir/builders.py`) — there is no device-native DICOM anywhere in this
system. What this screen shows is a genuine DICOM file (a
Secondary Capture, Service-Object Pair (SOP) Class `1.2.840.10008.5.1.4.1.1.7` — the correct real
DICOM class for "a photographic image converted into DICOM", not a
scanner/MRI/CT native acquisition), built live from the JPEG's own pixel
data. It's real DICOM, produced by a real conversion — just not a capture
the imaging device itself ever produced.

Step 3 of the 6-step clinical pathway (see `pipeline_tag` below) — sits
between Data Acquisition (step 2) and Transmission (step 4), whose FHIR
Bundle is exactly what this step's own output (the DICOM Secondary Capture)
gets attached to as a second `Media` resource.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import Response
from nicegui import app, ui

from .. import api_client, pipeline_state
from ..config import is_native
from ..layout import montar_layout
from ..widgets import footnote_refs, open_lightbox, pipeline_strip, pipeline_tag, privacy_note


@app.get("/download/dicom/{image_id}")
def _download_dicom(image_id: str) -> Response:
    """Same-origin relative-URL proxy for the API's own GET
    /dicom/{image_id} — `ui.download.from_url()` needs a relative URL to
    behave as a plain download; NiceGUI's own docs warn that an absolute,
    cross-origin one (the API runs on its own port) makes the browser try
    to *view* the response instead of downloading it, which in the native
    (pywebview) window means the app's own view gets replaced by a raw
    browser-style page instead of a quiet file-save prompt. One extra hop
    through this dashboard process avoids both."""
    content = api_client.dicom_bytes(image_id)
    return Response(
        content=content,
        media_type="application/dicom",
        headers={"Content-Disposition": f'attachment; filename="{image_id}.dcm"'},
    )


#: Where native-mode downloads land — no save dialog (see `_download_dcm`'s
#: own docstring for why), so there needs to be one predictable, always-
#: writable place instead. Mirrors the browser's own default download
#: folder rather than inventing a project-specific one.
_DOWNLOAD_DIR = Path.home() / "Downloads"


async def _download_dcm(image_id: str) -> None:
    """The "Download .dcm file" button's handler — split by mode because
    the two run in genuinely different UI shells:

    - Native (pywebview) window: a real Windows "Save As" dialog
      (`webview.FileDialog.SAVE` via `app.native.main_window.
      create_file_dialog`) was tried here first, but Windows' common file
      dialogs (`GetSaveFileNameW`) turn out to fail outright — not just in
      pywebview's own child process, but even called directly in this
      process — whenever this app was launched the way its own shortcut
      launches it: `iniciar.bat`, itself started hidden (window style 0)
      by `Cervix-VIA AI.vbs`, used `start "" pythonw -m frontend.app` to
      launch the dashboard, and a process spawned via `start` from a
      hidden console loses access to the desktop's common-dialog UI
      entirely — `GetSaveFileNameW` returns 0 with
      `CommDlgExtendedError() == CDERR_DIALOGFAILURE (0xFFFF)`
      immediately, no exception, no dialog, nothing — confirmed with a
      bare ctypes call outside of pywebview entirely. Every other launch
      path tested (a visible console, PowerShell's `Start-Process`, `start
      /min`, or dropping `start` from `iniciar.bat` so `pythonw` runs
      directly) opened the dialog fine, but the one launch path that
      actually matters — the user's real desktop shortcut — is exactly
      the broken one. Rather than depend on a launch detail this fragile,
      this writes straight to `_DOWNLOAD_DIR` with no dialog at all — the
      same no-prompt behaviour a browser's own default download settings
      already give the browser-tab branch below.
    - Browser tab: a plain `<a download>` (no `target`, so it never opens
      a new tab or leaves this one; see `_download_dicom`'s own docstring
      for why it hits that relative proxy route rather than the API's own
      cross-origin URL) downloads straight to the browser's own default
      folder, no prompt — this branch just mirrors that.
    """
    if not is_native():
        ui.run_javascript(
            f"""
            const a = document.createElement('a');
            a.href = '/download/dicom/{image_id}';
            a.download = '{image_id}.dcm';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            """
        )
        return

    data = api_client.dicom_bytes(image_id)
    _DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target = _DOWNLOAD_DIR / f"{image_id}.dcm"
    target.write_bytes(data)
    ui.notify(f"Saved {target.name} to {_DOWNLOAD_DIR}", type="positive")


_STEPS: list[tuple[str, str, str]] = [
    (
        "cloud_download",
        "1. Fetch the source JPEG",
        "The API reads the archive JPEG straight off disk — the same file "
        "Data Acquisition and Capture & Assess already display, not a "
        "separate copy.",
    ),
    (
        "grid_on",
        "2. Decode pixel data",
        "Pillow decodes the JPEG into an RGB array; its shape gives the "
        "DICOM Rows/Columns/SamplesPerPixel directly — nothing is resized "
        "or recompressed.",
    ),
    (
        "badge",
        "3. Build the DICOM dataset",
        "pydicom builds a File Meta group (Service-Object Pair (SOP) Class = Secondary Capture "
        "Image Storage, Explicit VR Little Endian, UTF-8 character set "
        "ISO_IR 192) plus the Patient/Study/Series/Image modules. The "
        "Service-Object Pair (SOP)/Study/Series Instance Unique Identifiers (UIDs) are derived from the image id and "
        "its capture time, so the download, these tags, the preview and "
        "the FHIR Media link all describe the same object; the study is "
        "dated at capture, the content at conversion. Runs inside the API "
        "(app/dicom_convert.py), not this dashboard process.",
    ),
    (
        "memory",
        "4. Attach pixel data",
        "The raw RGB array bytes become PixelData, alongside the tags a "
        "reader needs to decode it: BitsAllocated, BitsStored, HighBit, "
        "PhotometricInterpretation=RGB, PlanarConfiguration.",
    ),
    (
        "verified",
        "5. Write, transmit, and verify",
        "Dataset.save_as(enforce_file_format=True) writes the 128-byte "
        "preamble + \"DICM\" magic + file meta + dataset, served at "
        "GET /dicom/{image_id} — the same URL the exam's FHIR Bundle now "
        "references as a second Media resource (see Transmission). The API "
        "also reads those exact bytes back with dcmread() and re-decodes "
        "pixel_array (GET /dicom/{image_id}/preview), so what you see "
        "below shows the file reads back and decodes pixel-identical — a "
        "round-trip check, not a full DICOM Information Object Definition (IOD) validation (e.g. "
        "dciodvfy), which has not been run.",
    ),
]


#: Every image converted this session, keyed by image_id (module-level, not
#: a local in `page()` — NiceGUI reruns `page()` from scratch on every
#: visit, so a plain local would forget every conversion result the moment
#: you navigate away and back; see pipeline_state.py's own docstring for
#: why this pattern is needed). Replayed into `result_area` on load.
_CONVERTED: dict[str, dict[str, str]] = {}


def clear_conversions() -> None:
    """Settings' own "Reset" and "New capture" buttons call this alongside
    api_client.reset_examinations(), pipeline_state.reset(),
    transmission.clear_log() and dashboard.clear_last_capture(), so this
    page doesn't keep showing conversion results for exams whose
    underlying records were just deleted."""
    _CONVERTED.clear()


@ui.page("/dicom")
def page() -> None:
    with montar_layout("/dicom", show_pipeline_strip=False):
        @ui.refreshable
        def pipeline_flow() -> None:
            pipeline_strip()

        with ui.element("div").classes("cva-pipeline-sticky w-full"):
            pipeline_flow()

        ui.label("DICOM Conversion").classes("text-2xl font-bold")
        pipeline_tag("Step 3 of 6 — DICOM Conversion")
        ui.label(
            "This system does use DICOM — pick an archive image below and "
            "it is converted, live, into a real DICOM file, "
            "then attached to the exam's FHIR Bundle (see Transmission) as "
            "a second Media resource, not just a standalone demo. What's "
            "still true: acquisition itself has no device-native DICOM "
            "output (see Transmission's imaging-format note) — no scanner "
            "or colposcope in this pipeline ever produces DICOM on its "
            "own, so every DICOM file here is this conversion's output, a "
            "Secondary Capture (Service-Object Pair (SOP) Class 1.2.840.10008.5.1.4.1.1.7) — the "
            "correct DICOM class for \"a photographic image converted into "
            "DICOM\", not a claim that the imaging device produced it "
            "natively."
        ).classes("text-sm text-grey-6")
        with ui.column().classes("cva-banner w-full gap-1 px-3 py-2"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("verified", size="20px").classes("text-[var(--cor-accent)]")
                ui.label(
                    "Standards note: Secondary Capture is the DICOM "
                    "Information Object Definition the standard itself "
                    "defines for a derived or converted image — as opposed "
                    "to a native modality acquisition (CT, MR, a real "
                    "colposcope's own DICOM output) [1]. Using it here for "
                    "a JPEG-to-DICOM conversion is the standards-correct "
                    "application of DICOM, not an approximation of it."
                ).classes("text-sm")
            footnote_refs([
                "NEMA PS3.3-2023. Digital Imaging and Communications in "
                "Medicine (DICOM), Part 3: Information Object Definitions "
                "— Secondary Capture Image Information Object Definition (IOD).",
            ])
        privacy_note(
            "Privacy (LGPD/HIPAA): DICOM's Patient module (PatientID, "
            "PatientName) is exactly the kind of field LGPD classes as "
            "sensitive personal data (\"dado pessoal sensível\", Art. 5, "
            "II, and Art. 11) and HIPAA as protected health information "
            "when linked to an individual. This screen "
            "only ever writes the pseudonymous demo case id into those "
            "fields, never a real identity — see docs/privacy.md."
        )

        ui.label("How the conversion works").classes("text-lg font-semibold mt-4")
        with ui.column().classes("w-full gap-2"):
            for icon, title, desc in _STEPS:
                with ui.row().classes("cva-card items-start gap-3 p-3 w-full flex-nowrap"):
                    ui.icon(icon, size="22px").classes("text-[var(--cor-accent)] mt-1 shrink-0")
                    with ui.column().classes("gap-0 flex-1 min-w-0"):
                        ui.label(title).classes("font-semibold text-base")
                        ui.label(desc).classes("text-sm text-grey-6")

        ui.label("Images available to convert").classes("text-lg font-semibold mt-4")
        images = api_client.demo_images()
        result_area = ui.column().classes("w-full gap-4 mt-2")
        for _image_id, _tags in _CONVERTED.items():
            _render_result(result_area, _image_id, _tags)

        async def _mark_converted() -> None:
            # Reset first so converting again — even though this stage is
            # already green from an earlier conversion — visibly reloads
            # that header box (unstarted -> spinner -> green) rather than
            # it just staying green the whole time.
            pipeline_state.unmark_green(pipeline_state.DICOM_STAGE)
            pipeline_state.set_stage_spinning(pipeline_state.DICOM_STAGE, spinning=True)
            pipeline_flow.refresh()
            await asyncio.sleep(0.6)
            pipeline_state.set_stage_spinning(pipeline_state.DICOM_STAGE, spinning=False)
            pipeline_state.mark_green(pipeline_state.DICOM_STAGE)
            pipeline_flow.refresh()

        with ui.row().classes("items-center gap-3"):
            convert_all_button = ui.button(
                f"Convert all {len(images)} image(s)", icon="dynamic_form"
            ).props("color=primary")
            all_progress = ui.label("").classes("text-sm text-grey-6")

        async def _on_convert_all() -> None:
            convert_all_button.props("loading")
            ok = 0
            failed: list[str] = []
            try:
                for i, img in enumerate(images, start=1):
                    image_id = img["image_id"]
                    all_progress.set_text(f"Converting {i}/{len(images)} — {image_id}")
                    try:
                        tags = api_client.dicom_tags(image_id)
                        _CONVERTED[image_id] = tags
                        _render_result(result_area, image_id, tags)
                        ok += 1
                    except Exception as exc:  # noqa: BLE001
                        failed.append(f"{image_id} ({exc})")
                    await asyncio.sleep(0)
                if ok:
                    await _mark_converted()
                if failed:
                    all_progress.set_text(f"Done: {ok} converted, {len(failed)} failed.")
                    ui.notify(
                        f"{ok} converted, {len(failed)} failed: {'; '.join(failed[:3])}",
                        type="warning",
                    )
                else:
                    all_progress.set_text(f"Done: all {ok} image(s) converted.")
                    ui.notify(f"All {ok} image(s) converted to DICOM.", type="positive")
            finally:
                convert_all_button.props(remove="loading")

        convert_all_button.on_click(_on_convert_all)

        with ui.element("div").classes("grid gap-4 w-full").style(
            "grid-template-columns:repeat(auto-fill,minmax(220px,1fr))"
        ):
            for img in images:
                _source_card(img, result_area, _mark_converted)


def _source_card(img: dict, result_area: ui.column, on_converted) -> None:
    image_id = img["image_id"]
    with ui.card().classes("cva-card p-3 gap-2"):
        ui.image(api_client.image_url(image_id)).classes(
            "w-full rounded cursor-pointer"
        ).on(
            "click", lambda u=api_client.image_url(image_id): open_lightbox(u)
        ).tooltip("Click to view enlarged")
        ui.label(image_id).classes("font-semibold")
        ui.label(f'Case: {img["case_id"]}').classes("text-xs text-grey-6")
        ui.label(img["role"]).classes("text-xs text-grey-6 italic")
        convert_button = ui.button("Convert to DICOM", icon="transform")

        async def _on_click(i=image_id) -> None:
            convert_button.props("loading")
            try:
                tags = api_client.dicom_tags(i)
                _CONVERTED[i] = tags
                _render_result(result_area, i, tags)
                await on_converted()
                ui.notify(f'{i} converted to DICOM ({tags["File size"]})', type="positive")
            except Exception as exc:  # noqa: BLE001
                ui.notify(f"Conversion failed: {exc}", type="negative")
            finally:
                convert_button.props(remove="loading")

        convert_button.on_click(_on_click)


def _render_result(result_area: ui.column, image_id: str, tags: dict[str, str]) -> None:
    with result_area:
        with ui.card().classes("cva-card w-full p-4"):
            ui.label(f"Conversion result — {image_id}").classes("text-lg font-semibold")
            with ui.row().classes("w-full gap-4 flex-wrap items-start mt-2"):
                with ui.column().classes("gap-1"):
                    ui.label("Original JPEG").classes("text-xs text-grey-6 uppercase")
                    ui.image(api_client.image_url(image_id)).classes(
                        "w-64 rounded cursor-pointer"
                    ).on(
                        "click", lambda u=api_client.image_url(image_id): open_lightbox(u)
                    ).tooltip("Click to view enlarged")
                with ui.column().classes("gap-1"):
                    ui.label("Decoded back from the DICOM PixelData").classes(
                        "text-xs text-grey-6 uppercase"
                    )
                    ui.image(api_client.dicom_preview_url(image_id)).classes(
                        "w-64 rounded cursor-pointer"
                    ).on(
                        "click", lambda u=api_client.dicom_preview_url(image_id): open_lightbox(u)
                    ).tooltip("Click to view enlarged")
                    ui.label("Pixel-identical — this is dcmread().pixel_array, not the JPEG.").classes(
                        "text-xs text-grey-6 italic"
                    )
                with ui.column().classes("gap-1 flex-1 min-w-[280px]"):
                    ui.label("DICOM tags written").classes("text-xs text-grey-6 uppercase")
                    with ui.grid(columns=2).classes("gap-x-4 gap-y-1 text-sm"):
                        for k, v in tags.items():
                            ui.label(k).classes("text-grey-6")
                            ui.label(v).classes("font-mono text-xs break-all")
                    ui.button(
                        "Download .dcm file",
                        icon="download",
                        on_click=lambda i=image_id: _download_dcm(i),
                    ).props("unelevated dense").style(
                        "background:var(--cor-accent)!important;color:white!important;margin-top:8px"
                    )
