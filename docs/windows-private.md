# CrowdGuard on a private Windows GPU PC

The RTX PC hosts the dashboard, simulation, camera, video decoder and AI models. Use the dashboard on that PC only. Keep port 8001 bound to loopback. Do not publish this server through a proxy, remote login or a tunnel. Anyone with dashboard access can operate the host camera and select files on the host.

## 1. Start on this PC

Use an ordinary PowerShell window in the updated project directory. Stop any earlier local server with Ctrl+C. If this PC already has the verified CUDA environment, skip installation and run `.\start-private.bat`.

For a clean install, use 64-bit Python 3.12, a compatible NVIDIA driver, internet access for the downloads and FFmpeg. Check the driver with `nvidia-smi`. The setup supports the Python launcher and the Windows Store `python3.12` command. To keep a previous environment for recovery, close its programs and run the following once. Keep your `weights` folder and camera calibration.

```powershell
if (Test-Path -LiteralPath .venv) {
    Rename-Item -LiteralPath .venv -NewName ('.venv-backup-' + (Get-Date -Format yyyyMMdd-HHmmss)) -ErrorAction Stop
}
.\setup.bat --private
```

Wait for **Private setup complete**. Setup installs CUDA PyTorch, the default person and vehicle detectors and SmolVLM2, then tests scene inference. If your use meets the optional CrowdHuman checkpoint's non-commercial terms, run `.\.venv\Scripts\python.exe download_models.py --with-crowdhuman` for the dense crowd option. [Model options](../README.md#environment-variables)

The launcher finds FFmpeg on PATH or reads the first line of `ffmpeg-path.local.txt` in the project folder. This machine-specific file is ignored by Git. To set it on another PC, replace the sample path below with the actual executable location. An existing `CROWDGUARD_FFMPEG` environment variable takes priority.

```powershell
Set-Content -LiteralPath ffmpeg-path.local.txt -Value 'C:\ffmpeg\bin\ffmpeg.exe' -Encoding ascii
```

Start the app from the project directory and leave this window open.

```powershell
.\start-private.bat
```

Wait for **Application startup complete** and open [CrowdGuard](http://127.0.0.1:8001/). The launcher uses one worker, disables proxy headers and reload, and requires CUDA for simulation, detection and scene descriptions. The first start may take a minute. If startup fails, check the console, driver, free VRAM and FFmpeg path. Clear any external-camera registry setting before using this local capture profile.

## 2. Verify the dashboard

- Open [readiness](http://127.0.0.1:8001/ready) and look for `ready`. In [vision status](http://127.0.0.1:8001/api/vision/status), confirm that `crowd` and `traffic` are loaded on `cuda:0`. The detector memory counter excludes SmolVLM2, which runs in its own process. Use `nvidia-smi` to see total device memory in use.
- In **Vision Capture**, select **Upload & scan from this device** for one trusted recording up to 512 MiB. Replay starts once the transfer finishes and replaces the previous capture. The temporary file is removed when replay ends or you stop it. **PC Files** and **PC Folder** open pickers on the RTX PC. For larger recordings use a host path and **Scan**. **Live Camera** uses the RTX PC's camera.
- Check that frames advance and that scene descriptions update with video time every 15 seconds. A two-minute clip should show the last sample at 1:45. A file with no frame count can remain unverified even after FFmpeg checks it. [Replay checks](edge-pilot.md)
- Test Autopilot in the simulation. Camera and replay sessions enter shadow mode, which blocks automatic gate changes. To map real observations onto the floor plan, first [calibrate the camera](edge-pilot.md#calibrate-a-fixed-camera). Uncalibrated video still shows detections and descriptions. Metric depth and [multi-camera ingestion](multi-camera.md) require separate venue configuration.

## 3. Stop or restart

Stop capture, then press Ctrl+C in the server window to release GPU memory. Restart with `.\start-private.bat`. Keep the machine awake during processing.

## Sharing without remote access to your PC

For occasional reviews, process the clip locally, review the output and share only approved results. Remove sensitive imagery, camera labels and other identifying details before sharing. For an interactive demonstration on another computer, use a separate hosted deployment. Keep this PC disconnected from that deployment.

For a separate hosted trial, use the [Modal instructions](modal.md). The Windows launcher is only for local GPU use.

- For an interactive dashboard, try a **private** Hugging Face Docker Space with a T4 and a short sleep timer. Protected Spaces can still expose the running app publicly. [Visibility and hardware](https://huggingface.co/docs/hub/spaces-overview) · [Sleep settings](https://huggingface.co/docs/hub/spaces-gpus)
- For occasional video jobs, consider a Modal GPU function that scales down to zero between jobs. Run the dashboard separately, submit authenticated jobs and retrieve their results by job ID. [Scaling](https://modal.com/docs/guide/cold-start) · [Long-running requests](https://modal.com/docs/guide/webhook-timeouts)

The existing launcher targets Windows and enforces local access. A cloud build needs a Linux-compatible CUDA scene worker, authenticated HTTP and WebSocket access, and an upload-only interface with host paths, file pickers and host camera access disabled. Keep sessions isolated. Review provider data retention before sending footage. A hosted camera feed would need separate browser capture support.

Before adopting either service, verify with a non-sensitive test clip. Check that signed-out requests fail, all 1,800 Shibuya frames and eight scene samples are present, truncated recordings fail, temporary files are removed, and billing stops as expected. Measure startup time, processing time and cost per completed clip.

Changing this checkout leaves any previous cloud service unchanged. Retire it separately in the hosting account after saving anything you need.
