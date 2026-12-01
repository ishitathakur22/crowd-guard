"""Preview recorded shadow advisories or post them to a configured webhook."""

import argparse
from hashlib import sha256
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

if __package__:
    from .review_pilot_advisories import validate_advisory_event, warning_episodes
    from .review_pilot_events import nonnegative_number, read_jsonl
else:
    from review_pilot_advisories import validate_advisory_event, warning_episodes
    from review_pilot_events import nonnegative_number, read_jsonl


WEBHOOK_ENV = "CROWDGUARD_ADVISORY_WEBHOOK_URL"
DEFAULT_TIMEOUT_SEC = 5
MAX_TIMEOUT_SEC = 30
WARNING_ID = re.compile(r"pileup_[0-9]+_[0-9]+")


def prepare_advisories(events, max_gap, *, event_type="crowdguard_recorded_shadow_advisory"):
    payloads = []
    for episode in warning_episodes(events, max_gap):
        if not episode.appearance_recorded:
            continue
        if not WARNING_ID.fullmatch(episode.warning_id):
            raise ValueError("Expected a pileup_x_y warning ID in the event recording")
        first_seen = float(episode.first_seen_unix_sec)
        identity = json.dumps([episode.warning_id, episode.coverage_sha256, first_seen], separators=(",", ":"))
        payloads.append({
            "schema_version": 1,
            "event_type": event_type,
            "advisory_id": sha256(identity.encode("utf-8")).hexdigest(),
            "warning_id": episode.warning_id,
            "first_seen_unix_sec": first_seen,
            "forecast_eta_sec_at_first_seen": episode.forecast_eta_sec,
        })
    return payloads


def _is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def webhook_url(value):
    try:
        if value and value.isascii() and value.isprintable() and not any(char.isspace() for char in value):
            url = urlsplit(value)
            if (url.hostname and url.port != 0 and url.username is None and url.password is None and not url.fragment
                    and (url.scheme == "https" or (url.scheme == "http" and _is_loopback(url.hostname)))):
                return value
    except ValueError:
        pass
    raise ValueError("Configure an HTTPS webhook or a loopback HTTP webhook without credentials or a fragment")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class WebhookDeliveryError(RuntimeError):
    def __init__(self, message, *, retryable):
        super().__init__(message)
        self.retryable = retryable


def send_advisories(payloads, endpoint, timeout):
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    for index, payload in enumerate(payloads, start=1):
        request = Request(
            endpoint,
            method="POST",
            data=json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Idempotency-Key": payload["advisory_id"]},
        )
        try:
            with opener.open(request, timeout=timeout):
                pass
        except HTTPError as exc:
            exc.close()
            raise WebhookDeliveryError(
                f"Webhook delivery stopped after {index - 1} acknowledged advisories (HTTP {exc.code})",
                retryable=exc.code in (408, 429) or 500 <= exc.code < 600,
            ) from None
        except (URLError, OSError):
            raise WebhookDeliveryError(
                f"Webhook delivery stopped after {index - 1} acknowledged advisories (connection error)",
                retryable=True,
            ) from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path, help="one recording from record_pilot_events.py")
    parser.add_argument("--max-event-gap-sec", required=True, type=float, help="largest interval treated as continuous")
    parser.add_argument("--send", action="store_true", help="post advisories to the configured destination instead of previewing")
    parser.add_argument("--webhook-env", default=WEBHOOK_ENV, help="name of the environment variable containing the webhook URL")
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC, help="connection and read timeout per request")
    args = parser.parse_args()

    if not nonnegative_number(args.max_event_gap_sec) or args.max_event_gap_sec == 0:
        parser.error("--max-event-gap-sec must be finite and positive")
    if not nonnegative_number(args.timeout_sec) or not 0 < args.timeout_sec <= MAX_TIMEOUT_SEC:
        parser.error(f"--timeout-sec must be greater than 0 and at most {MAX_TIMEOUT_SEC}")

    try:
        events, _ = read_jsonl(args.events, validate_advisory_event)
        payloads = prepare_advisories(events, args.max_event_gap_sec)
        if args.send:
            endpoint = webhook_url(os.environ.get(args.webhook_env))
            send_advisories(payloads, endpoint, args.timeout_sec)
            print(f"Webhook acknowledged {len(payloads)} recorded shadow advisories.")
        else:
            print(json.dumps({"mode": "preview", "advisories": payloads}, indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Advisory relay failed. {exc}\n")


if __name__ == "__main__":
    main()
