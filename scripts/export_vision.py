"""Export calibrated observations or MOTChallenge tracker results from local files."""

import argparse
import asyncio
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import cv2

from backend.model_checkpoints import CROWD_MODEL_SPECS, crowd_worker_options, get_crowd_model_spec
from backend.vision.models import YOLOWorker
from backend.vision.pipeline import VisionPipeline, WEIGHTS_DIR


async def export_observations(video, calibration_path, weights, output):
    calibration_bytes = calibration_path.read_bytes()
    data = json.loads(calibration_bytes)
    calibration_sha256 = sha256(calibration_bytes).hexdigest()
    pipeline = VisionPipeline(
        grid_width=data["grid_width"],
        grid_height=data["grid_height"],
        calibration_path=calibration_path,
        person_weights=weights,
        include_traffic=False,
    )
    try:
        if pipeline.calibration is None:
            raise ValueError("An export needs a camera-bound calibration with measured coverage")
        status = pipeline.initialize()
        if not status["loaded"]:
            raise RuntimeError(status["unavailable"]["crowd"])
        with Path(video).open("rb") as stream:
            video_sha256 = file_digest(stream, "sha256").hexdigest()
        capture = await pipeline.open_capture(str(video))
        if capture is None:
            raise ValueError(f"Video could not be opened: {video}")

        def write_observation(frame):
            output.write(json.dumps({
                "timestamp_sec": frame.captured_at,
                "camera_id": frame.camera_id,
                "calibration_sha256": calibration_sha256,
                "video_sha256": video_sha256,
                "people": [asdict(person) for person in frame.people],
            }, allow_nan=False) + "\n")

        pipeline.on_observation = write_observation
        await pipeline.run_capture(capture, "replay", pipeline.calibration.camera_id,
                                   realtime=False, require_calibration=True)
        if pipeline.stream_status != "ended" or not pipeline.frame_count:
            raise RuntimeError("No complete calibrated export was produced")
    finally:
        pipeline.executor.shutdown()


def export_mot(images, weights, output, *, detect_only=False):
    frames = sorted(
        (int(path.stem), path) for path in images.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.stem.isdigit()
    )
    numbers = [number for number, _ in frames]
    if not numbers or numbers[0] < 1 or len(set(numbers)) != len(numbers):
        raise ValueError("Provide a MOTChallenge img1 directory with unique 1-based frame numbers")
    if detect_only and any(number != index for index, number in enumerate(numbers, start=1)):
        raise ValueError("A detection export for scoring needs consecutive image numbers starting at 1")

    worker = YOLOWorker(str(weights), "mot_export", classes=[0], track=not detect_only, **crowd_worker_options(weights))
    if not worker.load():
        raise RuntimeError(worker.load_error or f"Could not load the local person detector at {weights}")
    tracks = {}
    next_id = 1
    for frame_number, path in frames:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Image could not be read: {path}")
        for detection in worker.predict(image):
            track = detection.get("track_id")
            if detect_only:
                identity = -1
            elif track in tracks:
                identity = tracks[track]
            else:
                identity, next_id = next_id, next_id + 1
                if track is not None:
                    tracks[track] = identity
            left, top, right, bottom = detection["bbox"]
            output.write(
                f"{frame_number},{identity},{left+1:.3f},{top+1:.3f},{right-left:.3f},{bottom-top:.3f},"
                f"{detection['conf']:.3f},-1,-1,-1\n"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    observations = commands.add_parser("observations", help="export metre-grid JSONL for eval_venue.py")
    observations.add_argument("--video", type=Path, required=True)
    observations.add_argument("--calibration", type=Path, required=True)
    mot = commands.add_parser("mot", help="export pixel-space person boxes")
    mot.add_argument("--images", type=Path, required=True)
    mot.add_argument("--detect-only", action="store_true", help="export raw person detections without tracking")
    for command in (observations, mot):
        detector = command.add_mutually_exclusive_group()
        detector.add_argument("--weights", type=Path)
        detector.add_argument("--crowd-model", choices=tuple(CROWD_MODEL_SPECS))
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.weights is None:
        args.weights = (
            get_crowd_model_spec(args.crowd_model, weights_dir=WEIGHTS_DIR)["path"]
            if args.crowd_model is not None else WEIGHTS_DIR / "yolov8n.pt"
        )

    inputs = [args.weights]
    inputs += [args.video, args.calibration] if args.command == "observations" else [args.images]
    if args.out.resolve() in {path.resolve() for path in inputs}:
        parser.error("Output must be a separate file")
    temporary = None
    try:
        with NamedTemporaryFile(dir=args.out.parent, mode="w", encoding="utf-8", delete=False) as output:
            temporary = Path(output.name)
            if args.command == "observations":
                asyncio.run(export_observations(args.video, args.calibration, args.weights, output))
            else:
                export_mot(args.images, args.weights, output, detect_only=args.detect_only)
        temporary.replace(args.out)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
