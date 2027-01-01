"""Launch an ephemeral Modal session. No local inference or persistent endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import secrets
import asyncio


async def check_dashboard(url, password):
    import aiohttp
    url = url.rstrip("/")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as client:
        for _ in range(30):
            try:
                async with client.get(url + "/api/config") as response:
                    if response.status == 403:
                        break
                    if response.status == 200:
                        raise RuntimeError("Unauthorized access to configuration")
            except aiohttp.ClientConnectionError:
                pass
            await asyncio.sleep(2)
        else:
            raise RuntimeError("Dashboard did not become ready")
        headers = {"Origin": url}
        async with client.post(url + "/", headers=headers, data="key=" + password,
                               allow_redirects=False) as response:
            if response.status != 303:
                raise RuntimeError(f"Login returned HTTP {response.status}")
        for path in ("/static/index.html", "/ready", "/simulation/state", "/simulation/heatmap",
                     "/simulation/predictions", "/api/vision/status"):
            async with client.get(url + path) as response:
                response.raise_for_status()
        async with client.ws_connect(url + "/ws", origin=url) as ws:
            grid = await ws.receive_json(timeout=10)
            gate = grid["gates"][0]["gate_id"]
            for route, payload, key, expected in (
                ("/simulation/spawn", {"count": 10}, "spawned", 10),
                ("/gates/control", {"gate_id": gate, "action": "CLOSE"}, "status", "success"),
                ("/api/autopilot", {"enabled": True}, "enabled", True),
                ("/api/autopilot", {"enabled": False}, "enabled", False),
            ):
                async with client.post(url + route, headers=headers, json=payload) as response:
                    response.raise_for_status()
                    if (await response.json()).get(key) != expected:
                        raise RuntimeError(f"Unexpected response for {route}")
            print("Passed authentication, dashboard, WebSocket, spawn, gate, Autopilot, heatmap, forecast and vision status.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, help="Run the exact Shibuya test instead of the dashboard")
    parser.add_argument("--check-dashboard", action="store_true")
    args = parser.parse_args()
    clip = args.clip.read_bytes() if args.clip else None
    if clip is not None and hashlib.sha256(clip).hexdigest() != (
        "4803d4c19e97ccfcc12b179beb349f1390aa02680d14acc87828576eecac23f5"
    ):
        parser.error("Select the original two-minute Shibuya QA clip.")
    print("Check the active Modal workspace in Usage & Billing before continuing.")
    print("This prompt cannot verify billing. Cancel unless Starter, $0 spend limit and free credits are confirmed.")
    if input("Type ZERO to confirm those settings and start cloud compute: ") != "ZERO":
        raise SystemExit("Cancelled before cloud startup.")
    import modal
    from modal_cloud import app, session

    password = secrets.token_urlsafe(24)
    with modal.enable_output(), app.run():
        for result in session.remote_gen(clip, hashlib.sha256(password.encode()).digest()):
            if clip is not None:
                print(json.dumps(result, indent=2))
            elif args.check_dashboard:
                asyncio.run(check_dashboard(result, password))
                break
            else:
                print(f"Open {result} after startup. Temporary password: {password}", flush=True)
                print("One 10-minute session. Keep this terminal open.", flush=True)


if __name__ == "__main__":
    main()
