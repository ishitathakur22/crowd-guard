"""Download CrowdGuard's verified YOLO weights and optional dense-crowd or VLM weights."""

import argparse
from os import link, name as platform_name
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from backend.model_checkpoints import (
    CROWDHUMAN_REVISION,
    CROWDHUMAN_REPO,
    CROWDHUMAN_SHA256,
    CROWDHUMAN_SOURCE_FILENAME,
    CROWDHUMAN_WEIGHTS,
    DEFAULT_YOLO_SHA256,
    WEIGHTS_DIR,
    YOLO_RELEASE_URL,
    verify_checkpoint,
)


def _stage_and_publish(path: Path, expected_sha256: str, writer) -> Path:
    """Write checkpoint bytes via `writer(stream)`, verify SHA-256, and atomically publish to `path`."""
    if path.exists():
        verify_checkpoint(path, expected_sha256)
        return path

    staged = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            staged = Path(stream.name)
            writer(stream)
        verify_checkpoint(staged, expected_sha256)
        try:
            if platform_name == "nt":
                staged.rename(path)
            else:
                link(staged, path)
        except FileExistsError:
            verify_checkpoint(path, expected_sha256)
        return path
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def download_checkpoint(path, expected_sha256):
    def _fetch(stream):
        with urlopen(f"{YOLO_RELEASE_URL}/{path.name}", timeout=30) as response:
            copyfileobj(response, stream)

    _stage_and_publish(path, expected_sha256, _fetch)


def download_crowdhuman(weights_dir: Path = WEIGHTS_DIR) -> Path:
    """Download and verify the optional non-commercial CrowdHuman full-body detector."""
    target = Path(weights_dir) / CROWDHUMAN_WEIGHTS.name

    def _fetch(stream):
        from huggingface_hub import hf_hub_download

        cached = Path(
            hf_hub_download(
                repo_id=CROWDHUMAN_REPO,
                filename=CROWDHUMAN_SOURCE_FILENAME,
                revision=CROWDHUMAN_REVISION,
            )
        )
        verify_checkpoint(cached, CROWDHUMAN_SHA256)
        with cached.open("rb") as source:
            copyfileobj(source, stream)

    return _stage_and_publish(target, CROWDHUMAN_SHA256, _fetch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-crowdhuman",
        action="store_true",
        help="also download the optional YOLO26n-P2 CrowdHuman full-body weights (non-commercial CC BY-NC 4.0 / AGPL-3.0)",
    )
    parser.add_argument("--with-vlm", action="store_true", help="also download the optional scene model weights")
    args = parser.parse_args()

    try:
        WEIGHTS_DIR.mkdir(exist_ok=True)
        for filename, checksum in DEFAULT_YOLO_SHA256.items():
            print(f"Preparing {filename}...", flush=True)
            download_checkpoint(WEIGHTS_DIR / filename, checksum)

        if args.with_crowdhuman:
            print(
                f"Preparing {CROWDHUMAN_WEIGHTS.name} from {CROWDHUMAN_REPO} "
                "(non-commercial CC BY-NC 4.0 / AGPL-3.0)...",
                flush=True,
            )
            download_crowdhuman(WEIGHTS_DIR)

        if args.with_vlm:
            from backend.vision.vlm import download_vlm

            download_vlm()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Model preparation failed. {exc}\n")

    print("Model preparation complete.")


if __name__ == "__main__":
    main()
