"""Standalone test for the Android phone camera ("IP Webcam" app). Run this before main.py:

    python test_phone_camera.py

It reads the PHONE_CAMERA_* lines from .env and never prints the password.
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import cv2
from src.camera.camera import Camera
from src.camera.hikvision import CameraConfigError, port_open

SECONDS = 10
SNAPSHOT = Path("logs/phone_test.jpg")


def main():
    ip = os.getenv("PHONE_CAMERA_IP", "").strip()
    port = int(os.getenv("PHONE_CAMERA_PORT", "").strip() or 8080)
    if not ip:
        print("FAIL: PHONE_CAMERA_IP is empty in .env. Write the IP that the IP Webcam app shows.")
        return 1
    print(f"[1/3] .env OK: ip={ip} port={port}")
    if not port_open(ip, port, timeout=3):
        print("FAIL: the phone does not answer. Is 'Start server' pressed in the app, "
              "is the phone on the same Wi-Fi as the Mac, and is the screen on?")
        return 1
    print("[2/3] Phone answers on the network")
    try:
        cap = Camera("phone")._open("phone")
    except (CameraConfigError, ConnectionError) as e:
        print(f"FAIL: {e}. If you set a login in the app, fill PHONE_CAMERA_USERNAME and PHONE_CAMERA_PASSWORD.")
        return 1

    frame, count, started = None, 0, time.monotonic()
    while time.monotonic() - started < SECONDS:
        ok, f = cap.read()
        if not ok:
            break
        frame, count = f, count + 1
    elapsed = time.monotonic() - started
    cap.release()
    if frame is None:
        print("FAIL: connected, but no picture came.")
        return 1
    SNAPSHOT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(SNAPSHOT), frame)
    h, w = frame.shape[:2]
    print(f"[3/3] PASS: {count} frames in {elapsed:.1f}s = {count / elapsed:.1f} FPS, {w}x{h}")
    print(f"Snapshot saved: {SNAPSHOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
