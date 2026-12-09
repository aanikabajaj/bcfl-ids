# Real-device test

Captures a real device's traffic on your own network, turns it into the project's 115 features and scores it. Use only on your own devices and network. `captures/` is ignored by git.

Steps (phone camera: DroidCam app on each phone, same router as the laptop):

1. `hold_stream.py`: keeps a phone's DroidCam stream open so it sends steady camera traffic to this laptop.
   `python -m real_device.hold_stream --url http://<phone-ip>:4747/video --seconds 3600 --out real_device/captures/<name>/<phone>`
2. `capture.ps1`: starts and stops a Windows `pktmon` capture of the phones' packets (run as administrator; default IPs are the two phones, change `-PhoneIp`).
   `powershell -ExecutionPolicy Bypass -File real_device\capture.ps1 -Action start -Name <name>` ... `-Action stop -Name <name>`
3. `strip_capture.py`: run by the stop action. Converts the Wi-Fi frames to Ethernet, drops the duplicate copy `pktmon` records, keeps only packet headers and real sizes, so no picture data is stored. `pcaplite.py` reads the result.
4. `make_features.py`: one feature extractor per phone over the capture, keeping one row in ten.
5. `fit_eval_normal.py`: fits one detector per phone on the first half of the normal capture (saved in `artifacts/real_models/<phone>`), counts alerts on the unseen last 45%, and scores the same rows with the shared lab model for comparison.

First result (9 December 2026, one hour, two phones): own detectors about 2 alerts/hour (Android) and 7 (iPhone) on unseen normal traffic; the shared lab model flags nearly every row. See the results document and report section 10.19.

The air purifier was tried: its traffic goes through a second laptop's hotspot, which could not be captured without that laptop's administrator access.

## Live run and attacks (9 December 2026)

6. `live_capture.ps1`: near-real-time capture in 10-second pieces (run as administrator, leave it open; create `captures/<name>/STOP` to end it).
7. `edge_run.py --chunks ...`: the project's own live detector (`live/edge.py`), reading each piece as it appears. Fixed a real bug first: pktmon's stop/restart between pieces leaves a ~1-second gap with no capture, which the detector's decayed statistics read as a pause in the phone's traffic, alerting at nearly every piece boundary (77 false alerts in a 15-minute check). The fix (`Runner.start_piece`/`end_piece`) removes each piece's measured gap from the detector's clock before scoring it; 0 false alerts in the same 15-minute check afterwards.
8. `attacks.py`: three mild attacks from this laptop against the user's own phones only (port scan, request flood, small UDP burst), with start/stop times logged for truth.

Result (corrected after a closer look at the raw alert episodes, not just the alert count): Android caught both of its own attacks (scan, flood), each with a realistic 23-25 s delay, with the alert lasting far longer afterwards than the attack itself - a real effect of the slowest decayed feature's ~100 s memory (N-BaIoT/Kitsune's lambda=0.01/s), not a new false alarm. The iPhone's three attacks are inconclusive in this run: an unrelated swing in two packet-size correlation features began 35 s before the attacks, and its ~100 s decay tail never cleared before the next of the iPhone's own closely-spaced attacks arrived, merging everything into one 541 s episode that can't be credited to any one attack. A repeat with more spacing between attacks is the clear next step. See report section 10.20 and the results document for the full detail.

Not done yet: the live dashboard (trust gate, fog, chain, IPFS) connected to the phones.
