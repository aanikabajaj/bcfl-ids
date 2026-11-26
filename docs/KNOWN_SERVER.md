# An attacker that only uses servers the device already talks to

Simulated lab, original model, no drift in the detection tests. The endpoint signals (the endpoint check at a re-baseline, `--new-server-vote`) cannot see such an attacker by construction. This was the first measurement.

## What was tried

The attacker sends to the device's main cloud server, same address and port. For comparison the same traffic goes to a server the device never used.

| Attacker | Rate and size | Source port | When |
|---|---|---|---|
| Flood | 200 packets/s, 60-1070 bytes | new each packet, as the lab's floods | 30 s in every 150 s |
| Junk | 120 packets/s, about 85 bytes | one connection | 30 s in every 150 s |
| Upload | 50 packets/s, 1300-1450 bytes | one connection | 30 s in every 150 s |
| Slow upload | 5 packets/s, about 1200 bytes | one connection | continuous |
| Trickle | 1 packet every 2 s, about 1200 bytes | one connection | continuous |

Figures leave out the attacker's rows within 20 s of one of the lab's random attacks, where an alert may be that attack. Seeds 307-309, 9 devices:

| Attacker | Rows alerted, familiar server | Rows alerted, new server |
|---|---|---|
| Flood | 99% | 98% |
| Junk | 11% | 0% |
| Upload | 8% | 0.2% |
| Slow upload | 2% | 1% |
| Trickle | 1% | 1% |

- **The familiar server is not what hides an attacker.** A flood of new connections is caught either way.
- **A quiet attacker on one connection is mostly missed either way.** The model flags only 0-20% of its rows (seeds 301-303), so no vote on flags can catch it. A single steady connection looks like the lab's normal streams.

## The added rule (`--server-volume-vote`, off by default)

`ServerVolumeVote` in `live/profile.py`. It does not use the model. During a device's first 15 minutes it records the most packets and bytes the device sent each endpoint in any 10 s. Afterwards it alerts when 3 times that is exceeded (floors: 10 packets, 4000 bytes). It watches only endpoints never sent more than 100 packets in 10 s while learning. The live web page and server do not set it.

**How it was shaped.** Windows, factor and floors came from seeds 301-303. A first version watched every endpoint; on seeds 304-306 it raised alerted normal rows from 2.1% to 6.5%, because two devices send large bursts whose size varies widely. The 100-packet limit was added then. **Seeds 307-309 were used for nothing but this table.**

| Familiar server, seeds 307-309 | Rows alerted before | With the rule |
|---|---|---|
| Junk | 11% | 44% |
| Upload | 8% | 39% |
| Slow upload | 2% | 36% |
| Trickle | 1% | 30% |
| Normal rows alerted | 2.33% | 2.33% |
| Flood | 98.5% | 98.6% |

Per device, share of the quiet attacker's rows alerted with the rule:

| Device | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Junk | 68% | 100% | 100% | 26% | 0% | 0% | 0% | 0% | 100% |
| Upload | 23% | 100% | 100% | 30% | 0% | 0% | 0% | 0% | 100% |
| Slow upload | 1% | 100% | 100% | 14% | 0% | 0% | 0% | 0% | 100% |
| Trickle | 1% | 86% | 88% | 9% | 0% | 0% | 0% | 0% | 87% |

The figures on devices 1 and 4 are what the model already caught.

**False alarms over 6 hours** (seeds 310-312, 9 devices): the rule added **none** on normal traffic, and none after a lasting change at 1 h of any of the three kinds (new service, stream boost, timing).

## Limits

- **It only protects devices that send their servers little** (here 2, 3 and 9). On the other six, an extra upload hides inside normal sending, and this remains open.
- **An attacker active during the learning period is learned.** Even a few seconds of it raised a test limit enough to hide the rest. Rows under another alert are skipped, but this attacker raises none.
- A limit learned once does not follow a lasting change. A server that legitimately starts receiving more would alert until the device relearns, and an operator's confirmation does not make it relearn. The lab's three kinds of drift did not trigger this.
- A rate below 3 times the learned maximum or under the floors passes: about 10 packets or 4000 bytes per 10 s on the quietest endpoint.
- Simulated lab only. Normal traffic there is more regular than real devices', so false alarms on real devices are unknown.

The measurement scripts were temporary and are not in the repository; the rule is tested in `tests/test_server_volume_vote.py`.
