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

First result (9 December 2026, one hour, two phones): own detectors about 2 alerts/hour (Android) and 7 (iPhone) on unseen normal traffic; the shared lab model flags nearly every row. Attacks and the live real-time run are not done yet. See the results document and report section 10.19.

The air purifier was tried: its traffic goes through a second laptop's hotspot, which could not be captured without that laptop's administrator access.
