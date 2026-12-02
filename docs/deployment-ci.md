# Continuous integration for deployment and the shadow pilot

The **Deployment smoke** workflow runs on pull requests, pushes to `main`, and manual runs from the repository's Actions tab. Its **Simulation-only deployment** job creates a fresh environment with the Python version from the Render Blueprint, installs `requirements-deploy.txt`, and checks the resolved dependencies with `pip check`. The smoke script starts the service on loopback and verifies HTTP state and an advancing WebSocket tick with vision disabled. [Local release check](edge-pilot.md#simulation-only-release-check)

Review the job log for dependency, startup, or dashboard transport failures before releasing. For a deliberate Render runtime upgrade, update `python-version` in the workflow to match `PYTHON_VERSION` in `render.yaml`. The job validates startup and transport using its own temporary service. [GitHub-hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)

The **Synthetic edge pilot** job installs the CPU edge environment on Ubuntu and checks calibrated observation ingestion, camera registry, overlap and handoff, replay and publishers, depth projection and worker recovery, the advisory relay, and the preflight, retention, and evidence tools. The loopback shadow-pilot rehearsal also verifies that expired observations clear and gate actuation stays blocked. Every selected test must run. The job uses generated fixtures, tiny ONNX graphs, and in-process or loopback transports. [Synthetic rehearsal](pilot-rehearsal.md)

Use the workflow's pilot commands to reproduce the selected regressions from a CPU edge environment. Collect real-camera accuracy and sustained throughput separately during the venue trial. [Edge pilot runbook](edge-pilot.md#review-and-recovery)

The Linux job installs the native GL, GLib, and XCB libraries required to import the pinned OpenCV wheel. It verifies the OpenCV import and CPU Torch build before pytest. The job summary lists failing or skipped test identities when pytest produces a report.
