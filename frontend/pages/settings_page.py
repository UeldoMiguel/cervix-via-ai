"""Settings — theme and the software's own configuration, read-only where
there's nothing meaningful for this MVP to let a user change yet.

Same role as the sibling `cachoeirinha-regulation` dashboard's own
`settings_page.py` (appearance + config values + a reload action) — the
only add here is the AI model's own configuration, since this project's
"settings" that actually matter (checkpoint, threshold) live in code
(app/paths.py), not a user-editable form, per the project plan's own
insistence that the threshold came from a documented re-tuning process
(ai/evaluation/*/threshold_retuning.md), not a slider.
"""
from __future__ import annotations

from nicegui import app, ui

from .. import api_client, pipeline_state
from ..config import ICON_ICO, api_base_url
from ..layout import montar_layout
from ..theme import ZOOM_MAX, ZOOM_MIN, aplicar_zoom, salvar_tema, salvar_zoom
from ..widgets import pipeline_tag
from . import dashboard, dicom, transmission


def _full_reset() -> int:
    """Everything a "start over" needs to actually mean it — not just the
    exam records (api_client.reset_examinations()) but every page's own
    module-level "last result" state too (pipeline_state.py's docstring
    explains why those exist: NiceGUI reruns each page from scratch on
    every visit, so without them a page would forget its own result the
    moment you navigate away — but that means a reset has just as many
    places to clear). Shared by both the "Reset" and "New capture" buttons
    below. Returns how many examination records were deleted."""
    result = api_client.reset_examinations()
    pipeline_state.reset()
    transmission.clear_log()
    dashboard.clear_last_capture()
    dicom.clear_conversions()
    return result["deleted"]


@ui.page("/settings")
def page() -> None:
    with montar_layout("/settings"):
        ui.label("Settings").classes("text-2xl font-bold")
        pipeline_tag("Cross-cutting — applies across the whole app")
        ui.label(
            "Objective: appearance, connection status and read-only model "
            "configuration for this deployment — nothing here is part of "
            "the clinical pathway itself."
        ).classes("text-sm text-grey-6")

        with ui.card().classes("cva-card w-full p-4"):
            ui.label("Appearance").classes("font-semibold")
            dark = ui.switch(
                "Dark theme", value=bool(app.storage.user.get("dark_mode", True))
            )
            dark.on_value_change(lambda e: (salvar_tema(e.value), ui.dark_mode(e.value)))

            ui.label("Page zoom").classes("font-semibold mt-3")
            zoom_label = ui.label(f"{aplicar_zoom()}%").classes("text-sm text-grey-6")
            zoom_slider = ui.slider(
                min=ZOOM_MIN, max=ZOOM_MAX, step=5, value=aplicar_zoom()
            ).props("label-always").classes("max-w-md")

            def _on_zoom_change(e) -> None:  # noqa: ANN001
                zoom_label.set_text(f"{int(e.value)}%")

            def _on_zoom_release() -> None:
                salvar_zoom(zoom_slider.value)
                ui.navigate.reload()

            zoom_slider.on_value_change(_on_zoom_change)
            zoom_slider.on("change", _on_zoom_release)
            ui.label(
                "Applies to page content only (not the header or menu). "
                "Reloads the page to take effect."
            ).classes("text-xs text-grey-6")

        with ui.card().classes("cva-card w-full p-4"):
            ui.label("Connections").classes("font-semibold")
            ui.label(f"API base URL: {api_base_url()}").classes("text-sm")
            try:
                health = api_client.health()
                ui.label("API status: reachable").classes("text-sm text-green-600")
            except Exception:  # noqa: BLE001
                health = {}
                ui.label("API status: not reachable").classes("text-sm text-red-500")
            ui.label(
                "The API and this dashboard each bind one fixed, exclusive "
                "port (8085 and 8080 by default) — API_PORT / DASHBOARD_PORT "
                "override either. Neither falls back to a different port if "
                "its own is taken; see portutil.py for why."
            ).classes("text-xs text-grey-6")

        with ui.card().classes("cva-card w-full p-4"):
            ui.label("AI model (read-only — see ai/vendor/PROVENANCE.md)").classes(
                "font-semibold"
            )
            for k, v in [
                ("Architecture", health.get("architecture", "—")),
                ("Checkpoint", health.get("model_version", "—")),
                ("Input image size", health.get("image_size", "—")),
                ("Decision threshold", health.get("classification_threshold", "—")),
                ("Inference device", health.get("device", "—")),
            ]:
                with ui.row().classes("justify-between w-full max-w-md"):
                    ui.label(k).classes("text-grey-6 text-sm")
                    ui.label(str(v)).classes("text-sm font-medium")

        with ui.card().classes("cva-card w-full p-4"):
            ui.label("About").classes("font-semibold")
            ui.label("Cervix-VIA AI — academic prototype, not a diagnostic device.").classes(
                "text-sm"
            )
            ui.label(
                "Every result is an AI-assisted assessment requiring clinical "
                "correlation, never a diagnosis."
            ).classes("text-sm text-grey-6")
            ui.label(f"Icon: {ICON_ICO.name}").classes("text-xs text-grey-6 mt-2")
            ui.button(
                "Reload dashboard", icon="refresh", on_click=lambda: ui.navigate.reload()
            ).props("unelevated").style(
                "background:var(--cor-accent)!important;color:white!important"
            )

        with ui.dialog() as reset_dialog, ui.card().classes("cva-card p-4"):
            ui.label("Reset all pipeline data?").classes("text-lg font-semibold")
            ui.label(
                "Permanently deletes every examination captured, reviewed "
                "and transmitted so far (Data Acquisition, Specialist "
                "Evaluation, Results, Examination History all go back to "
                "empty) and resets the pipeline strip and every page's own "
                "last result to unstarted. The demo image library itself "
                "is untouched — only the exam records this session "
                "created. This cannot be undone."
            ).classes("text-sm text-grey-6 max-w-sm")
            with ui.row().classes("gap-2 mt-3 justify-end w-full"):
                ui.button("Cancel", on_click=reset_dialog.close).props("flat dense")
                reset_confirm_btn = ui.button(
                    "Reset", icon="delete_forever", on_click=lambda: _on_reset()
                ).props("unelevated dense color=negative")

        def _on_reset() -> None:
            reset_confirm_btn.props("loading")
            try:
                deleted = _full_reset()
                reset_dialog.close()
                ui.notify(f"Reset complete — {deleted} examination(s) deleted.", type="positive")
            except Exception as exc:  # noqa: BLE001
                ui.notify(f"Reset failed: {exc}", type="negative")
            finally:
                reset_confirm_btn.props(remove="loading")

        with ui.dialog() as new_capture_dialog, ui.card().classes("cva-card p-4"):
            ui.label("Cancel current pipeline and start a new capture?").classes(
                "text-lg font-semibold"
            )
            ui.label(
                "Cancels every incomplete step of the pipeline run in "
                "progress — an exam still awaiting Specialist Evaluation, "
                "not yet transmitted, with no report in Results — and "
                "restarts from a clean slate: permanently deletes every "
                "examination captured, reviewed and transmitted so far, "
                "resets the pipeline strip and every page's own last "
                "result to unstarted, then opens Capture & Assess. The "
                "demo image library itself is untouched. This cannot be "
                "undone."
            ).classes("text-sm text-grey-6 max-w-sm")
            with ui.row().classes("gap-2 mt-3 justify-end w-full"):
                ui.button("Cancel", on_click=new_capture_dialog.close).props("flat dense")
                new_capture_confirm_btn = ui.button(
                    "Cancel pipeline & start new capture", icon="camera_alt",
                    on_click=lambda: _on_new_capture(),
                ).props("unelevated dense color=negative")

        def _on_new_capture() -> None:
            new_capture_confirm_btn.props("loading")
            try:
                _full_reset()
                ui.navigate.to("/capture")
            except Exception as exc:  # noqa: BLE001
                ui.notify(f"Reset failed: {exc}", type="negative")
                new_capture_confirm_btn.props(remove="loading")

        with ui.row().classes("w-full justify-end gap-3 mt-2"):
            ui.button(
                "New Capture", icon="camera_alt", on_click=new_capture_dialog.open
            ).props("unelevated").style(
                "background:var(--cor-accent)!important;color:white!important"
            )
            ui.button(
                "Reset", icon="restart_alt", on_click=reset_dialog.open
            ).props("unelevated color=negative")
