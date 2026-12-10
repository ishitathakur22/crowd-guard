"""Local registry for model exports selected for the embedded CrowdGuard pilot."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import time

from .model_checkpoints import verify_checkpoint


MODEL_FAMILIES = {
    "detection": ("ultralytics-yolo",),
    "forecast": ("crowd-trajectory-mlp-v1", "crowd-trajectory-gru-v1"),
    "condition": ("torchvision-mc3-18",),
}
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
_DIGEST = re.compile(r"[a-f0-9]{64}")
_MAX_MANIFEST_SIZE = 128 * 1024


@dataclass(frozen=True)
class PilotModel:
    task: str
    family: str
    version: str
    digest: str
    weights: Path
    weights_digest: str
    labels: tuple[str, ...]
    preprocessing: dict
    metrics: dict

    def verify_weights(self):
        verify_checkpoint(self.weights, self.weights_digest)

    def reference(self):
        return {"version": self.version, "digest": self.digest}


class PilotModels:
    """Store selections atomically. Mutations are serialized by the vision lock."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.state_path = self.directory / "pilot-state.json"

    def read(self, version, *, verify=False):
        if not isinstance(version, str) or not _VERSION.fullmatch(version):
            raise ValueError("Select a model version from the local registry")
        directory = self.directory / version
        manifest = directory / "manifest.json"
        if directory.resolve().parent != self.directory or manifest.is_symlink():
            raise ValueError("Model bundles must stay inside the local registry")
        with manifest.open("rb") as stream:
            raw = stream.read(_MAX_MANIFEST_SIZE + 1)
        if len(raw) > _MAX_MANIFEST_SIZE:
            raise ValueError("Model manifest is too large")
        entry = json.loads(raw)
        if not isinstance(entry, dict) or entry.get("schema_version") != 1 or entry.get("version") != version:
            raise ValueError("Model manifest schema or version is invalid")
        task = entry.get("task")
        family = entry.get("model_family")
        if not isinstance(task, str) or family not in MODEL_FAMILIES.get(task, ()):
            raise ValueError("Model family is unsupported for this pilot task")
        weights_name = entry.get("weights")
        suffix = r"(?:pt|safetensors)" if task == "forecast" else "pt"
        if not isinstance(weights_name, str) or not re.fullmatch(rf"[A-Za-z0-9][A-Za-z0-9_.-]*\.{suffix}", weights_name):
            formats = ".pt or .safetensors" if task == "forecast" else ".pt"
            raise ValueError(f"Model weights must be a local {formats} file inside the bundle")
        weights = directory / weights_name
        digest = entry.get("sha256")
        if weights.is_symlink() or not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise ValueError("Model weights need a valid SHA-256 digest")
        labels = entry.get("labels")
        if not isinstance(labels, list) or len(labels) > 1000 or any(
            not isinstance(label, str) or not (0 < len(label) <= 80) or not label.isprintable() for label in labels
        ) or len(set(labels)) != len(labels):
            raise ValueError("Model label list is invalid")
        for key in ("preprocessing", "metrics"):
            if not isinstance(entry.get(key), dict):
                raise ValueError(f"Model manifest requires a {key} object")
        model = PilotModel(task, family, version, sha256(raw).hexdigest(), weights, digest, tuple(labels),
                           entry["preprocessing"], entry["metrics"])
        if verify:
            model.verify_weights()
        return model

    def state(self):
        try:
            values = json.loads(self.state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"active": {}, "previous": {}, "replayed": {}}
        if not isinstance(values, dict) or not all(isinstance(values.get(key), dict)
                                                   for key in ("active", "previous", "replayed")):
            raise ValueError("Pilot model state is invalid")
        return values

    def resolve(self, task, reference):
        if reference is None:
            return None
        if not isinstance(reference, dict):
            raise ValueError("Pilot model selection is invalid")
        model = self.read(reference.get("version"), verify=True)
        if model.task != task or model.reference() != reference:
            raise ValueError("The model selection no longer matches its replayed export")
        return model

    def load_selection(self, references):
        return {task: self.resolve(task, ref) for task, ref in references.items() if ref is not None}

    def list_versions(self, state):
        versions = []
        for path in sorted(self.directory.glob("*/manifest.json")):
            try:
                model = self.read(path.parent.name)
            except (OSError, ValueError):
                continue
            replay = state["replayed"].get(model.digest)
            versions.append({"task": model.task, **model.reference(), "replay": replay,
                             "active": state["active"].get(model.task) == model.reference(),
                             "metrics": model.metrics})
        return versions

    def write_state(self, state):
        temporary = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(state, stream, allow_nan=False, indent=2)
            temporary.replace(self.state_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def record_replay(self, models, video_digest, camera_id, frame_count):
        state = self.state()
        for model in models.values():
            state["replayed"][model.digest] = {
                "version": model.version, "task": model.task, "video_sha256": video_digest,
                "camera_id": camera_id, "frames": frame_count, "completed_at": time(),
            }
        self.write_state(state)
