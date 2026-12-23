"""Tiny fake Hikvision camera for tests: RTSP over TCP with Digest login, one video in a loop."""

import hashlib
import re
import socket
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np

REALM, NONCE = "IP Camera(TEST)", "abc123"


def make_video(path, width=640, height=360, seconds=4, fps=25):
    out = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert out.isOpened(), "cannot write the test video"
    for i in range(seconds * fps):
        frame = np.full((height, width, 3), 60, np.uint8)
        cv2.rectangle(frame, (i * 4 % width, 100), (i * 4 % width + 60, 200), (0, 200, 255), -1)
        cv2.putText(frame, str(i), (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        out.write(frame)
    out.release()


class FakeCamera:
    def __init__(self, video, password, user="admin", port=0, seconds=4):
        self.data, self.seconds = Path(video).read_bytes(), seconds
        self.user, self.password = user, password
        self.wrong_logins = 0
        self.port = port
        self._clients = []

    def start(self):
        self._listener = socket.create_server(("127.0.0.1", self.port))
        self.port = self._listener.getsockname()[1]
        self._running = True
        threading.Thread(target=self._accept, args=(self._listener,), daemon=True).start()
        return self

    def stop(self):
        """Like pulling the camera's cable: port closed, all streams cut."""
        self._running = False
        try:
            self._listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._listener.close()
        for c in self._clients:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self._clients.clear()

    def _accept(self, listener):
        while self._running:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            self._clients.append(client)
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _login_ok(self, request, method):
        m = re.search(r"Authorization: Digest (.*)", request)
        if not m:
            return False
        p = dict(re.findall(r'(\w+)="([^"]*)"', m[1]))

        def h(s):
            return hashlib.md5(s.encode()).hexdigest()

        ha1 = h(f"{self.user}:{REALM}:{self.password}")
        good = p.get("response") == h(f"{ha1}:{NONCE}:{h(method + ':' + p.get('uri', ''))}")
        self.wrong_logins += not good
        return good

    def _serve(self, c):
        try:
            buf = b""
            while True:
                while b"\r\n\r\n" not in buf:
                    chunk = c.recv(4096)
                    if not chunk:
                        return
                    buf += chunk
                raw, _, buf = buf.partition(b"\r\n\r\n")
                request = raw.decode(errors="replace")
                method = request.split()[0]
                cseq = re.search(r"CSeq: *(\d+)", request)[1]

                def reply(status, headers="", body=""):
                    if body:
                        headers += f"Content-Length: {len(body)}\r\n"
                    c.sendall(f"RTSP/1.0 {status}\r\nCSeq: {cseq}\r\n{headers}\r\n{body}".encode())

                if method == "OPTIONS":
                    reply("200 OK", "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n")
                elif not self._login_ok(request, method):
                    reply("401 Unauthorized", f'WWW-Authenticate: Digest realm="{REALM}", nonce="{NONCE}"\r\n')
                elif method == "DESCRIBE":
                    sdp = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=x\r\nt=0 0\r\nm=video 0 RTP/AVP 33\r\na=control:track1\r\n"
                    reply("200 OK", "Content-Type: application/sdp\r\n", sdp)
                elif method == "SETUP":
                    reply("200 OK", "Session: 1\r\nTransport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n")
                elif method == "PLAY":
                    reply("200 OK", "Session: 1\r\n")
                    self._stream(c)
                    return
                else:
                    reply("200 OK")
        except OSError:
            pass
        finally:
            c.close()

    def _stream(self, c):
        size, seq = 7 * 188, 0
        chunks = [self.data[i:i + size] for i in range(0, len(self.data), size)]
        delay = self.seconds / len(chunks)
        while self._running:
            for chunk in chunks:
                rtp = struct.pack("!BBHII", 0x80, 33, seq & 0xFFFF, int(time.time() * 90000) & 0xFFFFFFFF, 1) + chunk
                c.sendall(b"$\x00" + struct.pack("!H", len(rtp)) + rtp)
                seq += 1
                time.sleep(delay)
