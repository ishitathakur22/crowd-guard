"""Exercise the upload endpoint and the actual replay models with the QA clip."""
import json
from pathlib import Path
import sys
import time


def verify(path):
    from fastapi.testclient import TestClient
    from backend import main

    started = time.monotonic()
    scenes = {}
    peaks = {}
    pipeline = main.vision_pipeline
    publish = pipeline.on_vision_update

    def record(data):
        publish(data)
        scene = data.get("vlm_analysis")
        if scene and scene.get("source") == "replay":
            scenes[scene["captured_at"]] = scene["summary"]
        for name, count in data.get("detections", {}).items():
            peaks[name] = max(count, peaks.get(name, 0))

    pipeline.on_vision_update = record
    try:
        with TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 1234)) as client:
            response = client.post("/api/vision/upload?extension=.mp4", content=path.read_bytes(),
                                   headers={"Content-Type": "application/octet-stream"})
            response.raise_for_status()
            if response.json()["status"] != "scanning":
                raise RuntimeError(response.json())
            while not main.vision_task.done():
                time.sleep(1)
            main.vision_task.result()
            state = client.get("/api/vision/status").json()
            health = state["capture_health"]
            report = dict(frames=state["frame"], total=state["total_frames"], status=state["stream_status"],
                          read_failures=health["read_failures"], device=state["model_manager"]["device"],
                          scene_model=health["scene_model"], scenes=scenes, peaks=peaks,
                          seconds=round(time.monotonic() - started, 2))
            if (state["frame"] != 1800 or state["total_frames"] != 1800 or state["stream_status"] != "ended"
                    or health["read_failures"] or sorted(scenes) != list(range(0, 120, 15))
                    or any(not peaks.get(name) for name in ("crowd", "traffic"))):
                raise RuntimeError(report)
            return report
    finally:
        pipeline.on_vision_update = publish


if __name__ == "__main__":
    import os
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", CROWD_SIM_DEVICE="cpu", CROWD_VISION_DEVICE="cpu",
                      OPENCV_OPENCL_RUNTIME="disabled", CROWDGUARD_PRIVATE_GPU="0")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from backend import main
    from backend.vision.vlm import LiveSceneVLM, _configure_cuda_libraries
    if getattr(main.vision_pipeline._scene_model, "device", None) == "cuda":
        # The Windows CUDA wheel still needs its runtime DLLs for CPU inference.
        _configure_cuda_libraries()
    main.vision_pipeline._scene_model = LiveSceneVLM(device="cpu")
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
