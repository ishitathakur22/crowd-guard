# CrowdGuard on Modal

## Permanent dashboard

Bookmark [CrowdGuard](https://aniketsidhu425--crowdguard-web.us-east.modal.run).
The password is stored locally in the Git-ignored file `secrets/dashboard-password.txt`.
Keep this file private. Modal Secret `crowdguard-login` contains only the SHA-256
digest of the randomly generated password in `LOGIN_SHA256`.

The dashboard runs on a single CPU container. Close all dashboard tabs after
use. A connected WebSocket or polling tab counts as activity even without
keyboard or mouse input. Modal's scale-down window is 60 seconds with zero
minimum containers. Requests to the public login page can also consume credits.
Keep the tab open throughout a replay. Sessions and in-memory results are lost
when the container stops. Reopen the bookmark and log in again to resume use.

After changing code, deploy from the project root with
`.\.venv-modal\Scripts\modal.exe deploy modal_web.py`. The trusted origin
in `modal_web.py` must match the HTTPS address assigned to the workspace.
The dashboard uses app-level authentication for HTTP and WebSockets. Use
`.\.venv-modal\Scripts\modal.exe app stop crowdguard` to disable the endpoint.
Check workspace usage and limits before redeploying or running extended tests.

## Optional temporary trial

Run from PowerShell in the project folder. The launcher runs inference on Modal CPUs. It does not start a server or load ML models on the Windows PC. Use only footage you have permission to send to Modal. The test sends the Shibuya video to the cloud. The app image contains application code, public checkpoints and the arrival profile. No local camera settings, activity logs or local model weights are needed.

## Before every run

1. In the [Modal dashboard](https://modal.com/), select a Starter workspace. Prefer a dedicated workspace with no other workloads. Open **Settings → Usage & Billing**. Confirm that you have unused, applicable compute credits and record the balance and current net charges.
2. Confirm a **$0 spend limit**. If a workspace has no payment method and Modal sets the usage cap equal to included credits, the default spend limit is zero. Otherwise check the saved custom limit. The usage limit applies before credits. The spend limit applies after credits. If you cannot confirm both the cap and free balance, stop. A time limit or the launcher's confirmation prompt alone cannot prevent a bill. [Modal budget rules](https://modal.com/docs/guide/budgets) · [Pricing](https://modal.com/pricing)
3. Use the isolated CLI environment. The first two commands are needed only on a new checkout. Never paste a Modal token into source code or chat.

```powershell
python3.12 -m venv .venv-modal
.\.venv-modal\Scripts\python.exe -m pip install modal==1.7.1
.\.venv-modal\Scripts\modal.exe token new
.\.venv-modal\Scripts\modal.exe profile list
```

Verify the active workspace matches the one you checked. Avoid running with different credentials in environment variables. Do not use the Windows GPU launcher for this trial.

## Test one recording

Use the original two-minute MP4. The launcher verifies its SHA-256 locally. Replace the example path with the full path on the PC. Enter ZERO only after checking billing. The first run builds a Linux image and downloads verified model files. Builds, startup and idle time can affect usage. No paid Model API is called.

```powershell
.\.venv-modal\Scripts\python.exe run_modal.py --clip 'C:\path\to\shibuya-crossing-2min.mp4'
```

The test submits one private function call without opening a web endpoint. It runs the upload route inside the container, checks 1,800 frames, zero read failures, person and vehicle detection, and eight timestamped descriptions. It prints a JSON report. This checks the application inside Modal. It does not measure browser upload throughput or test a live camera.

## Check actual usage

Check **crowdguard-trial** has stopped. Wait for Usage & Billing to update. Record the balances and net charges again. With no concurrent work or credit changes, the decrease in applicable credits is the cost covered by credits. Confirm the change in out-of-pocket charges is zero before running again. Use `.\.venv-modal\Scripts\modal.exe billing summary` before and after. Compare Credits, Network Egress Allowance and Billed Cost separately. These are workspace totals and may update with a delay. [Modal billing](https://modal.com/docs/guide/billing)

## Optional dashboard session

After repeating the billing check, run the launcher without a clip. Add `--check-dashboard` for an automated smoke test that ends the session after checking access, the dashboard, WebSocket, simulation, gates, Autopilot, heatmap, predictions and vision status.

```powershell
.\.venv-modal\Scripts\python.exe run_modal.py
```

The terminal prints a temporary HTTPS address and random password. Keep both private. Wait for startup before opening the address. Only the cloud container is reachable at this address. The session serves a single shared simulation. Check the connected dashboard, simulated gates and Autopilot before uploading a recording. Replay uses shadow mode. Physical camera access, server file pickers and host path scans are disabled. Use **Upload & scan from this device** for trusted clips up to 512 MiB. The browser test sends the selected clip to Modal.

The cloud session runs for up to ten minutes including startup, even if the browser closes. Press Ctrl+C in PowerShell to end early and confirm the app has stopped in Modal. The function timeout is 30 minutes, with one container maximum and zero warm containers configured. No scheduled or permanently deployed service is created. Recheck billing after each run.

## Offline checks

The existing project Python environment can run the regression suite and Shibuya replay without Modal. The replay requires the detector and VLM weights, FFmpeg and the installed scene runtime. These commands hide CUDA from the test processes.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:CROWD_SIM_DEVICE = 'cpu'
$env:CROWD_VISION_DEVICE = 'cpu'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\check_shibuya.py 'C:\path\to\shibuya-crossing-2min.mp4'
```
