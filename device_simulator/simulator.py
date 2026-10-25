"""Cervical Imaging Device Simulator — the IoT component (project plan §8).

Why an image-acquisition simulator and not a wearable: the clinical signal
here IS an image. A real device in this role would be a colposcope,
cervicography camera, or a smartphone-attached colposcopy adapter (all named
in the course brief's own list of acceptable acquisition devices, and all
used in the Nature reference paper this project cites). No such hardware is
available, and the course brief explicitly allows a documented simulator in
that case.

This does NOT capture a live image. It "captures" by serving one image from
the frozen, de-identified demo library (app/demo_registry.py) — the same
source the AI model was trained/evaluated on, never a real, unconsented
patient photograph. What IS real: the device identity, the timestamp, the
resolution (read from the actual JPEG), and the HTTP transmission to a
running API instance.

Flow this demonstrates end-to-end (project plan §6):
    DEVICE -> API (POST /predict) -> AI SERVICE -> FHIR -> CLINICAL UI

The device never runs the model itself — it only transmits what it
"captured" to the API, exactly like a real acquisition device would.

Run (with the API already running — see README.md):
    python device_simulator/simulator.py                  # one random capture
    python device_simulator/simulator.py --image-id AAFQ5  # a specific one
    python device_simulator/simulator.py --all              # all 12, in sequence
"""

from __future__ import annotations

import argparse
import random
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.demo_registry import DEMO_IMAGES, get_demo_image  # noqa: E402

_API_PORT_FILE = REPO_ROOT / ".runtime" / "api_port.txt"


def _default_api_url() -> str:
    """An API_PORT override changes what app/run_api.py actually binds —
    read the port it wrote instead of assuming the project default, 8085
    (not 8000, which collides with one of the user's other, unrelated
    desktop apps on this machine)."""
    if _API_PORT_FILE.exists():
        try:
            return f"http://127.0.0.1:{int(_API_PORT_FILE.read_text().strip())}"
        except ValueError:
            pass
    return "http://127.0.0.1:8085"


DEFAULT_API_URL = _default_api_url()


@dataclass(frozen=True)
class DeviceProfile:
    """Fixed identity of the simulated acquisition device — what a real
    device would report about itself (project plan §8, point 1)."""

    device_id: str = "cervicam-sim-01"
    model_name: str = "Cervical Imaging Device Simulator"
    manufacturer: str = "Cervix-VIA AI project (academic simulator, not a real medical device)"
    firmware_version: str = "0.1.0-sim"


@dataclass
class CaptureEvent:
    """One simulated acquisition — everything the brief asks a device to
    report: identification (via device_id), capture, timestamp,
    patient/exam identifier, metadata, resolution, image type, status."""

    capture_id: str
    device_id: str
    patient_ref: str
    image_id: str
    image_type: str
    resolution: str
    captured_at: str
    status: str  # "success" (the only outcome this simulator models — see class docstring)

    def as_dict(self) -> dict[str, Any]:
        return {
            "capture_id": self.capture_id,
            "device_id": self.device_id,
            "patient_ref": self.patient_ref,
            "image_id": self.image_id,
            "image_type": self.image_type,
            "resolution": self.resolution,
            "captured_at": self.captured_at,
            "status": self.status,
        }


class CervicalImagingDeviceSimulator:
    """Note on `status`: this simulator always reports "success" — it does
    not fabricate a random hardware-failure rate, because a made-up failure
    probability would be exactly the kind of invented data Rule 2 warns
    against (there is no real device to have measured a failure rate from).
    The `status` field exists on `CaptureEvent` so a future iteration with
    real hardware has somewhere honest to report an actual failure, not so
    this simulator can pretend to have one.
    """

    def __init__(self, profile: DeviceProfile | None = None, api_url: str = DEFAULT_API_URL):
        self.profile = profile or DeviceProfile()
        self.api_url = api_url.rstrip("/")

    def capture(self, image_id: str | None = None) -> CaptureEvent:
        """Simulates one acquisition event. Picks `image_id` from the frozen
        demo library at random if not given."""
        demo_image = get_demo_image(image_id) if image_id else random.choice(list(DEMO_IMAGES.values()))
        if demo_image is None:
            raise ValueError(
                f"Unknown demo image_id {image_id!r}. Known ids: {list(DEMO_IMAGES)}"
            )

        with Image.open(demo_image.path) as img:
            resolution = f"{img.width}x{img.height}"  # read from the real JPEG, not hard-coded

        return CaptureEvent(
            capture_id=str(uuid.uuid4()),
            device_id=self.profile.device_id,
            patient_ref=demo_image.case_id,
            image_id=demo_image.image_id,
            image_type="After acetic acid",
            resolution=resolution,
            captured_at=datetime.now(timezone.utc).isoformat(),
            status="success",
        )

    def send_to_api(self, event: CaptureEvent) -> dict[str, Any]:
        """POSTs the captured image reference + device_id to the AI service."""
        response = requests.post(
            f"{self.api_url}/predict",
            json={"image_id": event.image_id, "device_id": event.device_id},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def run_one(self, image_id: str | None = None, *, narrate: bool = True) -> dict[str, Any]:
        """Capture + transmit one image, printing the device's own console
        narration if `narrate` (on by default — this is meant to be watched
        during the live demo, not just called silently)."""
        tag = f"[{self.profile.device_id}]"
        if narrate:
            print(f"{tag} {self.profile.model_name} (fw {self.profile.firmware_version}) — initializing...")
            time.sleep(0.2)

        event = self.capture(image_id)
        if narrate:
            print(
                f"{tag} Capture {event.capture_id[:8]} — patient_ref={event.patient_ref} "
                f"image={event.image_id} type={event.image_type!r} "
                f"resolution={event.resolution} status={event.status} "
                f"at {event.captured_at}"
            )
            time.sleep(0.2)
            print(f"{tag} Transmitting to {self.api_url}/predict ...")

        result = self.send_to_api(event)

        if narrate:
            print(
                f"{tag} Server response — exam_id={result.get('exam_id')} "
                f"label={result.get('label')} "
                f"confidence={result.get('model_confidence'):.3f} "
                f"gradcam_url={result.get('gradcam_url')}"
            )
            print(f"{tag} Recommendation: {result.get('recommendation')}")

        return {"capture": event.as_dict(), "result": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-id", help="Specific demo image to capture (default: random)")
    parser.add_argument("--all", action="store_true", help="Capture and send every demo image in sequence")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help=f"Default: {DEFAULT_API_URL}")
    parser.add_argument("--device-id", default=DeviceProfile().device_id)
    args = parser.parse_args()

    if args.all and args.image_id:
        parser.error("--all and --image-id are mutually exclusive")

    profile = DeviceProfile(device_id=args.device_id)
    simulator = CervicalImagingDeviceSimulator(profile, api_url=args.api_url)

    image_ids = list(DEMO_IMAGES.keys()) if args.all else [args.image_id]
    for image_id in image_ids:
        simulator.run_one(image_id)
        print()


if __name__ == "__main__":
    main()
