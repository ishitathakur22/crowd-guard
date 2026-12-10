"""Published SHA-256 digests and specs for CrowdGuard's detector checkpoints."""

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

CROWDHUMAN_REPO = "wesjos/YOLO26n-Crowdhuman-FullBody-Detection"
CROWDHUMAN_REVISION = "03b5e8f854b70f47cb920fc871ead33b6ff5d5df"
CROWDHUMAN_SOURCE_FILENAME = "best.pt"
CROWDHUMAN_WEIGHTS = WEIGHTS_DIR / "yolo26n-crowdhuman-fullbody.pt"
CROWDHUMAN_SHA256 = "c28e56721cc7a4b9ebcf44920a5f3ecc0a401b5f4100ea1091b9e9ae114b74fa"

OPTIONAL_YOLO_SHA256 = {
    CROWDHUMAN_WEIGHTS.name.lower(): CROWDHUMAN_SHA256,
}

CROWD_MODEL_SPECS = {
    "default": {
        "mode": "default",
        "filename": "yolov8n.pt",
        "sha256": DEFAULT_YOLO_SHA256["yolov8n.pt"],
        "label": "Default (YOLOv8n)",
        "architecture": "YOLOv8n",
        "license": "AGPL-3.0",
        "non_commercial": False,
        "image_size": None,
        "iou": None,
        "max_det": None,
    },
    "crowdhuman": {
        "mode": "crowdhuman",
        "filename": CROWDHUMAN_WEIGHTS.name,
        "sha256": CROWDHUMAN_SHA256,
        "label": "Dense crowd · Full-body (YOLO26n-P2)",
        "architecture": "YOLO26n-P2",
        "license": "CC BY-NC 4.0 / AGPL-3.0",
        "non_commercial": True,
        "image_size": 640,
        "iou": 0.7,
        "max_det": 700,
        "repo": CROWDHUMAN_REPO,
        "revision": CROWDHUMAN_REVISION,
        "source_filename": CROWDHUMAN_SOURCE_FILENAME,
    },
}


def expected_yolo_sha256(filename: str) -> str | None:
    """Return the pinned SHA-256 digest for a known CrowdGuard YOLO checkpoint."""
    key = filename.lower()
    return DEFAULT_YOLO_SHA256.get(key) or OPTIONAL_YOLO_SHA256.get(key)


def get_crowd_model_spec(mode: str = "default", *, weights_dir: Path | None = None) -> dict:
    """Resolve configuration and checkpoint path for a supported crowd detection mode."""
    normalized = (mode or "default").strip().lower()
    spec = CROWD_MODEL_SPECS.get(normalized)
    if spec is None:
        supported = ", ".join(CROWD_MODEL_SPECS)
        raise ValueError(f"Unsupported crowd model mode {mode!r}; expected one of: {supported}")
    base_dir = WEIGHTS_DIR if weights_dir is None else Path(weights_dir)
    return {**spec, "path": base_dir / spec["filename"]}


def infer_crowd_model_mode(weights_path: str | Path) -> str | None:
    """Infer a registered crowd model mode from a local checkpoint filename."""
    name = Path(weights_path).name.lower()
    for mode, spec in CROWD_MODEL_SPECS.items():
        if spec["filename"].lower() == name:
            return mode
    return None


def crowd_worker_options(mode_or_weights: str | Path) -> dict:
    """Return non-default YOLOWorker inference options for a built-in mode or checkpoint path."""
    key = str(mode_or_weights).strip().lower()
    mode = key if key in CROWD_MODEL_SPECS else infer_crowd_model_mode(mode_or_weights)
    if mode is None:
        return {}
    spec = CROWD_MODEL_SPECS[mode]
    return {
        key: spec[key]
        for key in ("image_size", "iou", "max_det")
        if spec.get(key) is not None
    }


def verify_checkpoint(path, expected_sha256):
    if not path.is_file():
        raise ValueError(f"The model checkpoint {path.name} is missing. Run setup to fetch the official weights.")
    with path.open("rb") as stream:
        actual_sha256 = file_digest(stream, "sha256").hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"The model checkpoint {path.name} does not match its published SHA-256.")
