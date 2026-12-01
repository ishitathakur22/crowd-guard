# Relay recorded shadow advisories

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
