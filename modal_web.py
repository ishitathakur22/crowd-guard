"""Permanent single-operator dashboard. Deploy with modal deploy modal_web.py."""
import os
import modal
if modal.is_local():
    from modal_cloud import image
else:
    image = None

app = modal.App("crowdguard")


@app.function(image=image, cpu=2, memory=8192, min_containers=0, max_containers=1,
              scaledown_window=60, timeout=1800,
              secrets=[modal.Secret.from_name("crowdguard-login", required_keys=["LOGIN_SHA256"])])
@modal.concurrent(max_inputs=24)
@modal.asgi_app(label="crowdguard-web")
def web():
    from backend.main import app as dashboard
    from backend.cloud_session import CloudSession

    return CloudSession(dashboard, "https://aniketsidhu425--crowdguard-web.us-east.modal.run",
                        bytes.fromhex(os.environ["LOGIN_SHA256"]))
