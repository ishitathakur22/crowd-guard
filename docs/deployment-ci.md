# Continuous integration for the simulation deployment

The **Deployment smoke** workflow runs on pull requests, pushes to `main`, and manual runs from the repository's Actions tab. Its **Simulation-only deployment** job creates a fresh environment with the Python version from the Render Blueprint, installs `requirements-deploy.txt`, and checks the resolved dependencies with `pip check`. The smoke script starts the service on loopback and verifies HTTP state and an advancing WebSocket tick with vision disabled. [Local release check](edge-pilot.md#simulation-only-release-check)

Review the job log for dependency, startup, or dashboard transport failures before releasing. For a deliberate Render runtime upgrade, update `python-version` in the workflow to match `PYTHON_VERSION` in `render.yaml`. The job validates startup and transport using its own temporary service. [GitHub-hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)
