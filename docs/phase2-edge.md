# Phase 2 edge readiness

Run these commands from the repository root with the interpreter intended for the pilot. The check reports the running Python, the project virtual environment, package versions against repository pins, NVIDIA driver inventory, a small PyTorch tensor operation, ByteTrack and local checkpoint hashes.

```powershell
python scripts/check_edge.py
python scripts/check_edge.py --inference detect --frames 20
python scripts/check_edge.py --inference track --frames 20 --require-cuda
```

Use an absolute interpreter path if `python` resolves to a Windows Store alias. Use `--weights` with a trusted local `.pt` file to test a different person detector. Capture standard output in a file to retain the JSON report. An inventory-only run returns zero when it emits the report. An unsuccessful requested inference run or CUDA requirement returns one and includes the reason in the JSON.

The optional timing loads the real CrowdGuard worker, generates a 640×480 blank frame, warms the model once and reports the median and 95th percentile over the requested frames. CUDA timing includes synchronization. Tracking mode verifies the `lap` assignment binary and exercises the ByteTrack path on empty frames. Use approved annotated venue replay to measure detection and tracking accuracy. The check uses existing weights and temporary Ultralytics configuration with automatic installs and online checks disabled.

Pass `--image` with a local person image or `--video` with a local clip to test for positive detections and persistent track IDs. Use `--device cpu` or `--device cuda:0` to compare worker latency on identical inputs. Select explicit CUDA for device acceptance checks even when the app defaults to CPU.

Check `placement` in the report to see the effective app device alongside the diagnostic's selection. With `--device auto`, the check follows `CROWD_VISION_DEVICE` just as the dashboard does. For normal Windows CUDA detection, use `start.bat` with the CUDA environment. The `start-cpu.bat` launcher explicitly selects CPU for YOLO. SmolVLM2 uses the device recorded at setup. ByteTrack association and the simulation run on CPU. Check metric depth independently with the model and camera preflight. [Metric-depth preflight](pilot-setup-check.md)

### RTX 4060 laptop smoke test

The same local YOLOv8n checkpoint processed 30 repetitions of the Ultralytics bus image per mode after one warmup frame. Both tracking runs retained IDs across consecutive frames. ByteTrack association ran on CPU in both runs. [Ultralytics sample](https://github.com/ultralytics/yolov8#usage)

| Worker | CPU median / p95 | RTX 4060 median / p95 |
| --- | ---: | ---: |
| Person detection | 29.1 / 32.1 ms | 4.8 / 6.1 ms |
| Person detection with ByteTrack | 30.2 / 33.5 ms | 6.0 / 6.9 ms |
| Vehicle detection with YOLOv8s | 34.5 / 39.8 ms | 7.3 / 8.2 ms |

The opt-in SmolVLM2 CUDA check returned a description in 2.61 seconds on first use and 0.24 seconds on a warm synthetic image. The combined live capture path ran GPU YOLOv8n, YOLOv8s and SmolVLM2 together, using 3,427 MiB in the repeated-image test. The separate SmolVLM2 worker stayed warm and returned a second description in 0.27 seconds. Measuring accuracy and sustained throughput requires annotated video and the intended camera workload.

| Report result | Pilot follow-up |
| --- | --- |
| Project virtual environment is unusable | Run the check with a working Python interpreter and provision the project's pinned dependencies there. |
| NVIDIA device appears while PyTorch says CPU-only | Verify that the active interpreter loads the CUDA PyTorch build. Repeat with `--require-cuda` to confirm a tensor kernel runs on that GPU. |
| ByteTrack reports missing or incompatible `lap` | Provision the pinned tracking dependency for the same interpreter, then run `--inference track`. |
| Weights are missing or their hash differs from the recorded pilot artifact | Place the intended checkpoint locally and repeat the inventory. |

For camera calibration and replay evaluation, follow the [edge pilot runbook](edge-pilot.md) and [venue validation guide](venue-validation.md).
