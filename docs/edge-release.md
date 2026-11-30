# Record and verify an edge release for rollback

Before an edge pilot, use the same Python environment that will run CrowdGuard. Record the release in a clean Git checkout. Keep the matching checkout, configuration files, and checkpoints in their approved local storage so they are available during a restore.

Assign a stable label to each file you want to verify. Supply paths relative to the configuration or model root. Include the venue layout, arrival or physics profile when used, and any registry file and its referenced calibrations. Include each active model checkpoint and, if enabled, the SmolVLM2 projector and enable marker. Choose labels that can remain in your local report.

```powershell
New-Item -ItemType Directory -Force reports | Out-Null
.\.venv\Scripts\python.exe scripts/edge_release.py capture --config-root C:\pilot --config venue=venue.json --config registry=cameras.json --config north=calibrations/north.json --model person=yolov8n.pt --out reports/edge-release.json
```

Model paths default to the checkout's `weights/` folder. Set `--model-root` when checkpoints live elsewhere. Repeat `--config` or `--model` to include additional files. The manifest contains the Git revision, worktree cleanliness, Python platform and version, installed package versions, and the size and SHA-256 hash for each labeled file. File names, file contents, environment values, camera images, and camera stream URLs are excluded. Keep the manifest under ignored `reports/` or in approved local storage.

Keep the launch command and nonsecret settings in the local pilot runbook. Record values such as `ENABLE_VISION`, `CROWDGUARD_PILOT`, and `CROWD_VISION_DEVICE`. Record which labeled files are selected through variables such as `CROWD_VENUE_LAYOUT` and `CROWDGUARD_CAMERA_REGISTRY`, and through publisher arguments such as `--calibration` and `--weights`. Restore those settings alongside the files and retrieve any bearer token from the approved secret store.

## Compare a restored release

After restoring the code, runtime, and files, run the verifier with the same labels in the restored checkout. Paths can be relative to different local roots after a move. The verifier reads the artifacts and package metadata directly.

```powershell
.\.venv\Scripts\python.exe scripts/edge_release.py verify --config-root C:\pilot --config venue=venue.json --config registry=cameras.json --config north=calibrations/north.json --model person=yolov8n.pt --manifest reports/edge-release.json
```

The verifier emits JSON and exits with `0` for a match, `1` for different or missing inputs, and `2` if the manifest or invocation cannot be used. A local change in either checkout prevents a verified match because the committed revision cannot identify that change. Package build suffixes count toward equality. Run the deployment smoke and pilot rehearsal for the restored profile to verify startup and fallback. [Edge pilot runbook](edge-pilot.md)
