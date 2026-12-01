"""Download CrowdGuard's verified YOLO weights and optional SmolVLM2 weights."""

import argparse
from os import link, name as platform_name
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from backend.model_checkpoints import DEFAULT_YOLO_SHA256, WEIGHTS_DIR, YOLO_RELEASE_URL, verify_checkpoint


def download_checkpoint(path, expected_sha256):
    if path.exists():
        verify_checkpoint(path, expected_sha256)
        return

    staged = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            staged = Path(stream.name)
            with urlopen(f"{YOLO_RELEASE_URL}/{path.name}", timeout=30) as response:
                copyfileobj(response, stream)
        verify_checkpoint(staged, expected_sha256)
        try:
            if platform_name == "nt":
                staged.rename(path)
            else:
                link(staged, path)
        except FileExistsError:
            verify_checkpoint(path, expected_sha256)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-vlm", action="store_true", help="also download the optional scene model weights")
    args = parser.parse_args()

    try:
        WEIGHTS_DIR.mkdir(exist_ok=True)
        for filename, checksum in DEFAULT_YOLO_SHA256.items():
            print(f"Preparing {filename}...", flush=True)
            download_checkpoint(WEIGHTS_DIR / filename, checksum)

        if args.with_vlm:
            from backend.vision.vlm import download_vlm

            download_vlm()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Model preparation failed. {exc}\n")

    print("Model preparation complete.")


if __name__ == "__main__":
    main()
