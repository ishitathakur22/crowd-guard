# Relay shadow advisories

## Watch live advisories

Run the relay on the same machine as the shadow-mode dashboard. The default command prints one JSON object per newly observed advisory to standard output. Use `--port` for a different dashboard port, or `--duration-sec` for a timed rehearsal.

```powershell
python scripts/relay_live_advisories.py --max-event-gap-sec 2
```

The relay waits for consecutive snapshots from the same fresh camera session and measured footprint. It issues an advisory when an observed cell first appears with a predictive warning. An existing warning at startup, after reconnect, or after a coverage change establishes the new baseline. Replay, simulated cells, and current breaches do not generate live advisory messages. The forecast must also come from the current source and its capture time must fall within the configured frame-age limit plus one forecast refresh interval.

Set `CROWDGUARD_ADVISORY_WEBHOOK_URL` to the venue-approved receiver and use `--send` to enable POST requests. The receiver must support HTTPS, except for HTTP on loopback during local rehearsal. The relay does not follow redirects.

```powershell
python scripts/relay_live_advisories.py --send --timeout-sec 3
```

The payload event type is `crowdguard_live_shadow_advisory`. Each payload carries the advisory ID, warning ID, first-seen Unix time, and forecast ETA. Use the `Idempotency-Key` header to deduplicate delivery attempts for an episode. The relay retries a transient connection or HTTP failure at most once, with the same key and only before the freshness deadline. Use one relay per dashboard to avoid duplicate subscriptions. Advisory messages are for staff review and do not send gate commands.

The sender keeps at most 32 waiting advisories in memory. A full queue drops new entries and reports the drop to standard error. The relay discards pending entries when a feed expires, changes, disconnects, or stops. It reports how many were discarded. A request already sent may still reach the receiver. Acknowledgements, failures and reconnect notices also appear on standard error. Press `Ctrl+C` to stop the relay.

## Relay recorded shadow advisories

Use the relay to review and optionally forward the first appearance of each forecast advisory in a completed shadow-pilot event recording. Record periodic dashboard updates so the relay can establish the start of an advisory episode from consecutive snapshots with the same camera coverage. Use `--max-event-gap-sec` to set the largest gap treated as continuous. [Pilot event recording](pilot-event-recording.md)

Preview prints the exact list of payloads to standard output.

```powershell
python scripts/relay_pilot_advisories.py --events study/pilot-events.jsonl --max-event-gap-sec 2
```

An eligible payload describes a recorded predictive advisory from observed camera coverage. The relay combines repeated snapshots into one episode and skips already-active advisories when a recording begins or coverage resumes. Each payload includes the stable advisory ID, warning ID, original Unix timestamp, and forecast ETA in seconds at that timestamp. The event type is `crowdguard_recorded_shadow_advisory`. Receivers should display these as recorded pilot observations.

Configure a venue-approved receiver that accepts this JSON. Set `CROWDGUARD_ADVISORY_WEBHOOK_URL` in the local environment using the approved HTTPS endpoint. HTTP is available for loopback receivers during rehearsal. Run the command with `--send` to post the previewed advisories.

```powershell
python scripts/relay_pilot_advisories.py --events study/pilot-events.jsonl --max-event-gap-sec 2 --send --timeout-sec 5
```

Each POST carries an `Idempotency-Key` equal to the advisory ID. A receiver can use it to deduplicate repeated deliveries of the same episode. The relay stops at the first failed request and reports the number already acknowledged. Check the receiver's records before repeating a send. Store the event recording or a saved preview in an approved local directory such as `study/` or `reports/`.
