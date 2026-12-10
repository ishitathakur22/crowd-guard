"""Publish calibrated pedestrian positions from one live camera to CrowdGuard."""

import argparse
import asyncio
from dataclasses import asdict
from http.client import IncompleteRead
from ipaddress import ip_address
import json
import logging
import os
from pathlib import Path
from ssl import SSLCertVerificationError
import sys
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.model_checkpoints import CROWD_MODEL_SPECS, get_crowd_model_spec
from backend.publisher_health import PublisherDepthHealth

DEFAULT_WEIGHTS = ROOT / "weights" / "yolov8n.pt"
REQUEST_TIMEOUT_SEC = 5
LIVE_RETRY_START_SEC = 0.5
LIVE_RETRY_MAX_SEC = 8.0
TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
DEPTH_STATUS_INTERVAL_SEC = 15.0
logger = logging.getLogger(__name__)


def camera_source(value):
    if value.isascii() and value.isdecimal():
        return int(value)
    try:
        parsed = urlsplit(value)
        if parsed.scheme in {"rtsp", "rtsps", "http", "https"} and parsed.hostname:
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Provide a camera index or an RTSP/HTTP stream URL")


def ingest_url(server):
    try:
        parsed = urlsplit(server)
        if (parsed.scheme in {"http", "https"} and parsed.hostname and parsed.port != 0
                and parsed.username is None and parsed.password is None and not parsed.query and not parsed.fragment
                and server.isascii() and server.isprintable() and not any(char.isspace() for char in server)):
            if parsed.scheme == "https" or parsed.hostname == "localhost" or ip_address(parsed.hostname).is_loopback:
                return server.rstrip("/") + "/ingest/vision"
    except ValueError:
        pass
    raise ValueError("Provide an HTTPS server URL or a loopback HTTP URL without credentials, a query, or a fragment")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class TransientDeliveryError(RuntimeError):
    """The server may have committed the request even when its reply was lost."""


class ObservationPublisher:
    """Send one observation at a time. Slow requests apply backpressure to capture."""

    def __init__(self, server, token, calibration):
        self.url = ingest_url(server)
        if not token or not token.isascii() or not token.isprintable() or any(character.isspace() for character in token):
            raise ValueError("Set CROWDGUARD_VISION_TOKEN to the server's bearer token")
        self.authorization = f"Bearer {token}"
        self.calibration = calibration
        self.active_session = None
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())
        self._retry_after = 0.0
        self._retry_delay = 0.0

    def _request(self, method, url, status, payload=None):
        headers = {"Authorization": self.authorization, "Accept": "application/json"}
        data = None
        if payload is not None:
            data = json.dumps(payload, allow_nan=False).encode()
            headers["Content-Type"] = "application/json"
        request = Request(url, data=data, method=method, headers=headers)
        try:
            with self.opener.open(request, timeout=REQUEST_TIMEOUT_SEC) as response:
                body = json.loads(response.read(4096))
        except HTTPError as exc:
            code = exc.code
            with exc:
                if code == 503:
                    try:
                        problem = json.loads(exc.read(4096))
                    except (OSError, ValueError, IncompleteRead):
                        problem = None
                    if isinstance(problem, dict) and problem.get("detail") == "External observation ingest is disabled":
                        raise RuntimeError("External observation ingest is disabled on the server") from None
            error = TransientDeliveryError if code in TRANSIENT_HTTP_STATUSES else RuntimeError
            raise error(f"Observation server rejected {method} (HTTP {code})") from None
        except URLError as exc:
            if isinstance(exc.reason, SSLCertVerificationError):
                raise RuntimeError("Could not verify the observation server's TLS certificate") from None
            raise TransientDeliveryError(f"Could not reach the observation server for {method}") from None
        except SSLCertVerificationError:
            raise RuntimeError("Could not verify the observation server's TLS certificate") from None
        except (OSError, IncompleteRead):
            raise TransientDeliveryError(f"Could not reach the observation server for {method}") from None
        except ValueError:
            raise RuntimeError("Invalid response from the observation server") from None
        if not isinstance(body, dict) or body.get("status") != status:
            raise RuntimeError(f"Observation server did not accept {method}. Check its vision configuration.")

    def publish(self, frame, *, metric_depth=None):
        calibration = self.calibration
        if (frame.source != "camera" or frame.camera_id != calibration.camera_id
                or frame.calibration_revision != calibration.revision):
            raise ValueError("Published observations must match the configured camera and calibration")
        payload = {
            "camera_id": calibration.camera_id,
            "session_id": frame.session_id,
            "sequence": frame.sequence,
            "timestamp": frame.captured_at,
            "frame_size": calibration.frame_size,
            "calibration_revision": calibration.revision,
            "detections": [asdict(person) for person in frame.people],
        }
        if metric_depth is not None:
            payload["metric_depth"] = PublisherDepthHealth.model_validate(metric_depth).model_dump()
        if self.active_session is not None and self.active_session != frame.session_id:
            self.disconnect(self.active_session)
        # A request may have reached the server even when its reply was lost.
        self.active_session = frame.session_id
        self._request("POST", self.url, "success", payload)

    def publish_live(self, frame, *, metric_depth=None):
        """Resume on a newer capture after temporary network or server failures."""
        if monotonic() < self._retry_after:
            return
        try:
            self.publish(frame, metric_depth=metric_depth)
        except TransientDeliveryError as exc:
            if not self._retry_delay:
                logger.warning("Camera delivery interrupted. Will retry with a fresh observation. %s", exc)
                self._retry_delay = LIVE_RETRY_START_SEC
            else:
                self._retry_delay = min(self._retry_delay * 2, LIVE_RETRY_MAX_SEC)
            # Leave the camera session open. Never retry a particular frame since
            # the server may already have advanced its sequence on the first POST.
            self._retry_after = monotonic() + self._retry_delay
        else:
            if self._retry_delay:
                logger.info("Camera delivery recovered")
                self._retry_after = self._retry_delay = 0.0

    def disconnect(self, session_id):
        if session_id is None or self.active_session != session_id:
            return
        query = urlencode({"camera_id": self.calibration.camera_id})
        url = f"{self.url}/{quote(session_id, safe='')}?{query}"
        try:
            self._request("DELETE", url, "stopped")
        except (RuntimeError, ValueError) as exc:
            logger.warning("Could not close the camera session. The server will expire it. %s", exc)
            return
        self.active_session = None

    def close(self):
        self.disconnect(self.active_session)


async def publish_camera(source, calibration_path, weights, server, token, *,
                         metric_depth_config=None, metric_depth_mode="compare", metric_depth_timeout=0.15,
                         metric_depth_venue=None, metric_depth_device="auto"):
    from backend.vision.pipeline import VisionPipeline

    if not weights.is_file():
        raise ValueError("The person detector needs a local model checkpoint")
    data = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
    dimensions = tuple(data.get(key) for key in ("grid_width", "grid_height")) if isinstance(data, dict) else ()
    if not dimensions or any(type(value) not in (int, float) or value <= 0
                             or (isinstance(value, float) and not value.is_integer()) for value in dimensions):
        raise ValueError("Calibration needs positive integer grid_width and grid_height")
    width, height = map(int, dimensions)
    walls = ()
    if metric_depth_config is not None:
        if metric_depth_venue is None and metric_depth_mode in ("screen", "fuse"):
            raise ValueError(f"Publisher metric-depth {metric_depth_mode} mode requires --metric-depth-venue")
        if metric_depth_venue is not None:
            from backend.venue import VenueLayout

            try:
                venue = VenueLayout.load(metric_depth_venue)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise ValueError("Publisher metric depth requires a valid venue layout") from exc
            if (venue.width, venue.height) != (width, height):
                raise ValueError("Metric-depth venue grid does not match the camera calibration")
            walls = venue.walls

    pipeline = VisionPipeline(
        source=source, grid_width=width, grid_height=height,
        calibration_path=calibration_path, person_weights=weights, include_traffic=False,
        include_scene_descriptions=False,
        metric_depth_config=metric_depth_config, metric_depth_mode=metric_depth_mode,
        metric_depth_timeout=metric_depth_timeout, metric_depth_walls=walls, metric_depth_device=metric_depth_device,
    )
    publisher = None
    try:
        calibration = pipeline.calibration
        if calibration is None:
            raise ValueError("The publisher needs a camera-bound calibration with measured coverage")
        publisher = ObservationPublisher(server, token, calibration)
        pipeline.on_observation = publisher.publish_live
        if metric_depth_config is not None:
            if not await asyncio.to_thread(pipeline.prepare_metric_depth, calibration.camera_id):
                raise ValueError(pipeline.metric_depth_status()["detail"])
            next_depth_status = 0.0

            def publish_with_depth_status(frame):
                nonlocal next_depth_status
                status = pipeline.metric_depth_status()
                publisher.publish_live(frame, metric_depth=PublisherDepthHealth.from_capture_status(status))
                now = monotonic()
                if now >= next_depth_status:
                    print(json.dumps({"metric_depth": status}), file=sys.stderr, flush=True)
                    next_depth_status = now + DEPTH_STATUS_INTERVAL_SEC

            pipeline.on_observation = publish_with_depth_status
        pipeline.on_observation_lost = publisher.disconnect
        status = await asyncio.to_thread(pipeline.initialize)
        if not status["loaded"]:
            raise RuntimeError(status["unavailable"]["crowd"])

        pipeline.prepare()
        capture = await pipeline.open_capture(source)
        if capture is None:
            raise RuntimeError("Could not open the configured camera source")
        print(f"Publishing {calibration.camera_id} on {status['device']}", flush=True)
        await pipeline.run_capture(capture, "camera", calibration.camera_id, require_calibration=True)
        if metric_depth_config is not None:
            print(json.dumps({"metric_depth": pipeline.metric_depth_status()}), file=sys.stderr, flush=True)
        if pipeline.stream_status == "error":
            raise RuntimeError("The camera publisher stopped after a capture or delivery error")
    finally:
        if metric_depth_config is not None:
            await pipeline.close_metric_depth()
        if publisher is not None:
            publisher.close()
        pipeline.executor.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--source", type=camera_source, required=True)
    parser.add_argument("--server", required=True, help="HTTPS or loopback HTTP base URL of the observation server")
    detector = parser.add_mutually_exclusive_group()
    detector.add_argument("--weights", type=Path)
    detector.add_argument("--crowd-model", choices=tuple(CROWD_MODEL_SPECS))
    parser.add_argument("--metric-depth-config", type=Path, help="local, calibration-bound metric-depth configuration")
    parser.add_argument("--metric-depth-mode", choices=("compare", "screen", "fuse"), default="compare")
    parser.add_argument("--metric-depth-timeout-sec", type=float, default=0.15, help="screen/fuse deadline (0.01–1 second)")
    parser.add_argument("--metric-depth-venue", type=Path, help="venue layout for depth projection, required in screen/fuse")
    parser.add_argument("--metric-depth-device", default="auto", help="depth inference device (auto, cpu, cuda or cuda:N)")
    args = parser.parse_args()
    if args.metric_depth_config is None and (args.metric_depth_mode != "compare" or args.metric_depth_venue):
        parser.error("Metric-depth mode and venue settings require --metric-depth-config")
    weights = (
        args.weights if args.weights is not None
        else get_crowd_model_spec(args.crowd_model, weights_dir=ROOT / "weights")["path"]
        if args.crowd_model is not None else DEFAULT_WEIGHTS
    )

    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ.setdefault("YOLO_OFFLINE", "True")
    try:
        asyncio.run(publish_camera(args.source, args.calibration, weights, args.server,
                                   os.environ.get("CROWDGUARD_VISION_TOKEN"),
                                   metric_depth_config=args.metric_depth_config,
                                   metric_depth_mode=args.metric_depth_mode,
                                   metric_depth_timeout=args.metric_depth_timeout_sec,
                                   metric_depth_venue=args.metric_depth_venue,
                                   metric_depth_device=args.metric_depth_device))
    except KeyboardInterrupt:
        print("Camera publisher stopped")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
