# Phase 2 edge readiness

Run these commands from the repository root with the interpreter intended for the pilot. The check reports the running Python, the project virtual environment, package versions against repository pins, NVIDIA driver inventory, a small PyTorch tensor operation, ByteTrack and local checkpoint hashes.

```powershell
python scripts/check_edge.py
python scripts/check_edge.py --inference detect --frames 20
python scripts/check_edge.py --inference track --frames 20 --require-cuda
```

Use an absolute interpreter path if `python` resolves to a Windows Store alias. Use `--weights` with a trusted local `.pt` file to test a different person detector. Capture standard output in a file to retain the JSON report. An inventory-only run returns zero when it emits the report. An unsuccessful requested inference run or CUDA requirement returns one and includes the reason in the JSON.

The optional timing loads the real CrowdGuard worker, generates a 640×480 blank frame, warms the model once and reports the median and 95th percentile over the requested frames. CUDA timing includes synchronization. Tracking mode verifies the `lap` assignment binary and exercises the ByteTrack path on empty frames. Use approved annotated venue replay to measure detection and tracking accuracy. The check uses existing weights and temporary Ultralytics configuration with automatic installs and online checks disabled.

| Report result | Pilot follow-up |
| --- | --- |
| Project virtual environment is unusable | Run the check with a working Python interpreter and provision the project's pinned dependencies there. |
| NVIDIA device appears while PyTorch says CPU-only | Verify that the active interpreter loads the CUDA PyTorch build. Repeat with `--require-cuda` to confirm a tensor kernel runs on that GPU. |
| ByteTrack reports missing or incompatible `lap` | Provision the pinned tracking dependency for the same interpreter, then run `--inference track`. |
| Weights are missing or their hash differs from the recorded pilot artifact | Place the intended checkpoint locally and repeat the inventory. |

For camera calibration and replay evaluation, follow the [edge pilot runbook](edge-pilot.md) and [venue validation guide](venue-validation.md).
