"""Published SHA-256 digests for CrowdGuard's default detector checkpoints."""

from hashlib import file_digest
from pathlib import Path


WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"
SURVEILLANCE_WEIGHTS = WEIGHTS_DIR / "crowdguard-person.pt"
SURVEILLANCE_SHA256 = "8b85178d49cd6d62d84c99fca85f79fbd7ae2bce62b92c4e11683ab0b254148e"
YOLO_RELEASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
# Official release metadata: https://github.com/ultralytics/assets/releases/expanded_assets/v8.4.0
DEFAULT_YOLO_SHA256 = {
    "yolov8n.pt": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "yolov8s.pt": "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a",
}


def verify_checkpoint(path, expected_sha256):
    if not path.is_file():
        raise ValueError(f"The model checkpoint {path.name} is missing. Run setup to fetch the official weights.")
    with path.open("rb") as stream:
        actual_sha256 = file_digest(stream, "sha256").hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"The model checkpoint {path.name} does not match its published SHA-256.")
