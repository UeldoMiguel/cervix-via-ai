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

Two transports:
    reference (default)  POST /predict {image_id, device_id}
    --upload             POST /devices/captures with the JPEG bytes themselves
                         (base64) and their SHA-256, as a real camera would

Streaming mode (--stream) runs the device continuously: one capture every
--interval seconds, until --count captures or Ctrl+C, with a live line per
capture and a summary at the end.

Run (with the API already running — see README.md):
    python device_simulator/simulator.py                            # one random capture
    python device_simulator/simulator.py --image-id AAFQ5            # a specific one
    python device_simulator/simulator.py --all                       # all 12, in sequence
    python device_simulator/simulator.py --upload --image-id AAFQ5   # send the pixels
    python device_simulator/simulator.py --stream --interval 3 --count 10 --upload
    python device_simulator/simulator.py --upload --file some.jpg    # rejected: no ROI mask
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import random
import statistics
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

    def upload_to_api(self, event: CaptureEvent, image_path: Path) -> dict[str, Any]:
        """Uploads the JPEG bytes themselves, with the device's own SHA-256,
        to POST /devices/captures (the server re-hashes and compares)."""
        data = image_path.read_bytes()
        response = requests.post(
            f"{self.api_url}/devices/captures",
            json={
                "device_id": event.device_id,
                "capture_id": event.capture_id,
                "captured_at": event.captured_at,
                "filename": image_path.name,
                "image_base64": base64.b64encode(data).decode("ascii"),
                "sha256": hashlib.sha256(data).hexdigest(),
            },
            timeout=60,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"HTTP {response.status_code}: {response.json().get('detail', response.text)}")
        return response.json()

    def stream(self, *, interval: float, count: int, upload: bool, image_id: str | None = None) -> None:
        """Continuous acquisition: one capture every `interval` seconds until
        `count` captures (0 = until Ctrl+C), printing one live line each."""
        tag = f"[{self.profile.device_id}]"
        mode = "upload (pixels)" if upload else "reference"
        limit = "until Ctrl+C" if count == 0 else f"{count} captures"
        print(f"{tag} Streaming every {interval:g}s, mode={mode}, {limit} -> {self.api_url}")
        latencies: list[float] = []
        labels: dict[str, int] = {}
        failures = n = 0
        try:
            while count == 0 or n < count:
                n += 1
                started = time.perf_counter()
                event = self.capture(image_id)
                try:
                    if upload:
                        result = self.upload_to_api(event, get_demo_image(event.image_id).path)
                    else:
                        result = self.send_to_api(event)
                except Exception as exc:  # noqa: BLE001 — a stream keeps going after one failed capture
                    failures += 1
                    print(f"{tag} #{n:03d} {event.captured_at[11:19]} {event.image_id:7} FAILED: {exc}")
                else:
                    elapsed = time.perf_counter() - started
                    latencies.append(elapsed)
                    labels[result["label"]] = labels.get(result["label"], 0) + 1
                    extra = f" {result['received_bytes'] / 1024:.0f} KB, sha256 ok" if upload else ""
                    print(f"{tag} #{n:03d} {event.captured_at[11:19]} {event.image_id:7} "
                          f"-> {result['label']:22} p={result['model_confidence']:.3f} "
                          f"exam={result['exam_id'][:8]} {elapsed * 1000:.0f} ms{extra}")
                if count == 0 or n < count:
                    time.sleep(max(0.0, interval - (time.perf_counter() - started)))
        except KeyboardInterrupt:
            print(f"{tag} Stream stopped by user.")
        if latencies:
            print(f"{tag} Summary: {len(latencies)} ok, {failures} failed, "
                  f"mean {statistics.mean(latencies) * 1000:.0f} ms, labels {labels}")

    def run_one(self, image_id: str | None = None, *, narrate: bool = True, upload: bool = False) -> dict[str, Any]:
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
            endpoint = "/devices/captures (JPEG upload)" if upload else "/predict"
            print(f"{tag} Transmitting to {self.api_url}{endpoint} ...")

        if upload:
            result = self.upload_to_api(event, get_demo_image(event.image_id).path)
        else:
            result = self.send_to_api(event)

        if narrate:
            print(
                f"{tag} Server response — exam_id={result.get('exam_id')} "
                f"label={result.get('label')} "
                f"confidence={result.get('model_confidence'):.3f} "
                f"gradcam_url={result.get('gradcam_url')}"
            )
            if upload:
                print(f"{tag} Upload: {result['received_bytes']} bytes, sha256 {result['sha256'][:16]}..., "
                      f"integrity verified={result['integrity_verified']}")
            print(f"{tag} Recommendation: {result.get('recommendation')}")

        return {"capture": event.as_dict(), "result": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-id", help="Specific demo image to capture (default: random)")
    parser.add_argument("--all", action="store_true", help="Capture and send every demo image in sequence")
    parser.add_argument("--upload", action="store_true",
                        help="Send the JPEG bytes (POST /devices/captures) instead of a reference")
    parser.add_argument("--file", type=Path,
                        help="With --upload: send this JPEG instead of a demo image (shows the rejection path)")
    parser.add_argument("--stream", action="store_true", help="Capture continuously (see --interval / --count)")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between captures in --stream mode (default 5)")
    parser.add_argument("--count", type=int, default=0, help="Captures in --stream mode (default 0 = until Ctrl+C)")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help=f"Default: {DEFAULT_API_URL}")
    parser.add_argument("--device-id", default=DeviceProfile().device_id)
    args = parser.parse_args()

    if args.all and args.image_id:
        parser.error("--all and --image-id are mutually exclusive")
    if args.stream and args.all:
        parser.error("--stream and --all are mutually exclusive")
    if args.file and not args.upload:
        parser.error("--file requires --upload")
    if args.interval <= 0 or args.count < 0:
        parser.error("--interval must be > 0 and --count >= 0")

    profile = DeviceProfile(device_id=args.device_id)
    simulator = CervicalImagingDeviceSimulator(profile, api_url=args.api_url)

    if args.file:
        event = simulator.capture(args.image_id)
        print(f"[{profile.device_id}] Uploading external file {args.file} ...")
        try:
            print(simulator.upload_to_api(event, args.file))
        except RuntimeError as exc:
            print(f"[{profile.device_id}] Server refused: {exc}")
        return

    if args.stream:
        simulator.stream(interval=args.interval, count=args.count, upload=args.upload, image_id=args.image_id)
        return

    image_ids = list(DEMO_IMAGES.keys()) if args.all else [args.image_id]
    for image_id in image_ids:
        simulator.run_one(image_id, upload=args.upload)
        print()


if __name__ == "__main__":
    main()
