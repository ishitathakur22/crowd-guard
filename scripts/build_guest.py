"""Build an offline position replay from the approved Shibuya fixture, using CPU only."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CLIP_HASH = "4803d4c19e97ccfcc12b179beb349f1390aa02680d14acc87828576eecac23f5"


async def build(clip):
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", CROWD_VISION_DEVICE="cpu", CROWD_SIM_DEVICE="cpu",
                      OPENCV_OPENCL_RUNTIME="disabled", OMP_NUM_THREADS="4", YOLO_AUTOINSTALL="False",
                      YOLO_OFFLINE="True", HF_HUB_OFFLINE="1")
    sys.path.insert(0, str(ROOT))
    from backend.vision.pipeline import VisionPipeline

    with clip.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != CLIP_HASH:
            raise ValueError("Expected the original two-minute Shibuya clip")
    pipeline = VisionPipeline(grid_width=1000, grid_height=1000, include_scene_descriptions=False,
                              calibration_path=ROOT / "guest" / "unused-calibration.json")
    if pipeline.calibration or not pipeline.initialize()["loaded"]:
        raise RuntimeError("Need uncalibrated image coordinates and local detectors")
    frames = []

    def observe(frame):
        frames.append([[round(p.x), round(p.y)] for p in frame.people])

    def update(data):
        if "detections" in data:
            frames[-1] = [data["detections"]["traffic"], frames[-1]]

    pipeline.on_observation = observe
    pipeline.on_vision_update = update
    pipeline.prepare()
    await pipeline.scan_videos([clip])
    if pipeline.stream_status != "ended" or len(frames) != 1800 or not all(len(f)==2 for f in frames):
        raise RuntimeError((pipeline.stream_status, len(frames), pipeline.capture_health()))
    data = dict(sha256=CLIP_HASH, fps=15, frames=frames)
    (ROOT / "guest" / "replay.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf8")
    print(len(frames), max(len(p) for _, p in frames), max(t for t, _ in frames))


if __name__ == "__main__":
    asyncio.run(build(Path(sys.argv[1])))
