"""Standalone Hikvision test. Run this before main.py:

    python test_rtsp.py

It reads the CAMERA_* lines from .env and never prints the password.
"""

import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import cv2
from src.camera.camera import Camera
from src.camera.hikvision import CameraAuthError, CameraConfigError, camera_settings, check_camera

SECONDS = 10
SNAPSHOT = Path("logs/rtsp_test.jpg")


def main():
    try:
        s = camera_settings()
        print(f"[1/3] .env OK: ip={s['ip']} port={s['port']} user={s['user']} channel={s['channel']}")
        check_camera(s)
        print("[2/3] Network, login and channel OK")
        cap = Camera("hikvision")._open("hikvision")
    except CameraConfigError as e:
        print(f"FAIL: {e}. Open .env and fill that line.")
        return 1
    except CameraAuthError as e:
        print(f"FAIL: {e}. Do not try many times: the camera can lock the account.")
        return 1
    except ConnectionError as e:
        print(f"FAIL: {e}. Check the cable, the IP address, and that the Mac is on the same network.")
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
