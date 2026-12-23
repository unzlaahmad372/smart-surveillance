"""Hikvision RTSP helpers: build the stream URL from .env and check it safely.

The password is read from the environment only. It must never be logged, so use
mask_url() whenever a camera source is printed.
"""

import hashlib
import os
import re
import secrets
import socket
from urllib.parse import quote

CONNECT_TIMEOUT = 3


class CameraConfigError(ConnectionError):
    """A required CAMERA_* line in .env is empty or wrong."""


class CameraAuthError(ConnectionError):
    """The camera rejected the username or password."""


def camera_settings():
    """Read the CAMERA_* lines. Raises CameraConfigError if one is missing."""
    ip = os.getenv("CAMERA_IP", "").strip()
    password = os.getenv("CAMERA_PASSWORD", "")
    if not ip:
        raise CameraConfigError("CAMERA_IP is empty in .env")
    if not password:
        raise CameraConfigError("CAMERA_PASSWORD is empty in .env")
    port = os.getenv("CAMERA_RTSP_PORT", "").strip() or "554"
    if not port.isdigit():
        raise CameraConfigError("CAMERA_RTSP_PORT in .env must be a number")
    return {
        "ip": ip,
        "port": int(port),
        "user": os.getenv("CAMERA_USERNAME", "").strip() or "admin",
        "password": password,
        "channel": os.getenv("CAMERA_CHANNEL", "").strip() or "102",
    }


def build_url(s, with_login=True):
    login = f"{quote(s['user'], safe='')}:{quote(s['password'], safe='')}@" if with_login else ""
    return f"rtsp://{login}{s['ip']}:{s['port']}/Streaming/Channels/{s['channel']}"


def mask_url(source):
    """Hide the login part of a URL so it is safe to log or show."""
    return re.sub(r"(://)[^/]*@", r"\1***@", str(source))


def port_open(ip, port, timeout=CONNECT_TIMEOUT):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def _describe(sock, url, cseq, auth=None):
    request = f"DESCRIBE {url} RTSP/1.0\r\nCSeq: {cseq}\r\nAccept: application/sdp\r\nUser-Agent: OmniGuard\r\n"
    if auth:
        request += f"Authorization: {auth}\r\n"
    sock.sendall((request + "\r\n").encode())
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    text = head.decode(errors="replace")
    length = re.search(r"^Content-Length:\s*(\d+)", text, re.I | re.M)
    while length and len(body) < int(length[1]):  # drain the body before the next request
        chunk = sock.recv(4096)
        if not chunk:
            break
        body += chunk
    status = re.match(r"RTSP/\d\.\d (\d{3})", text)
    return (int(status[1]) if status else 0), text


def _auth_header(head, url, user, password):
    digest = re.search(r"^WWW-Authenticate:\s*Digest\s+(.*)$", head, re.I | re.M)
    if not digest:
        from base64 import b64encode
        return "Basic " + b64encode(f"{user}:{password}".encode()).decode()
    p = {k.lower(): q or v for k, q, v in re.findall(r'(\w+)=(?:"([^"]*)"|([^\s,]+))', digest[1])}
    algo = p.get("algorithm", "MD5")
    new = hashlib.sha256 if algo.upper() == "SHA-256" else hashlib.md5

    def h(s):
        return new(s.encode()).hexdigest()

    realm, nonce = p.get("realm", ""), p.get("nonce", "")
    ha1, ha2 = h(f"{user}:{realm}:{password}"), h(f"DESCRIBE:{url}")
    header = f'Digest username="{user}", realm="{realm}", nonce="{nonce}", uri="{url}"'
    if "auth" in p.get("qop", ""):
        cnonce = secrets.token_hex(8)
        response = h(f"{ha1}:{nonce}:00000001:{cnonce}:auth:{ha2}")
        header += f', qop=auth, nc=00000001, cnonce="{cnonce}"'
    else:
        response = h(f"{ha1}:{nonce}:{ha2}")
    header += f', response="{response}"'
    if "algorithm" in p:
        header += f", algorithm={algo}"
    return header


def check_camera(s):
    """Check network, login and channel with at most ONE login attempt.

    Hikvision cameras lock the account after several wrong passwords, so this
    runs before the video library, which would retry blindly.
    """
    url = build_url(s, with_login=False)
    try:
        with socket.create_connection((s["ip"], s["port"]), timeout=CONNECT_TIMEOUT) as sock:
            sock.settimeout(CONNECT_TIMEOUT + 2)
            code, head = _describe(sock, url, 1)
            if code == 401:
                code, head = _describe(sock, url, 2, _auth_header(head, url, s["user"], s["password"]))
    except OSError as e:
        raise ConnectionError(f"Camera not reachable at {s['ip']}:{s['port']} ({e})") from None
    if code in (401, 403):
        raise CameraAuthError("Camera rejected the login: check CAMERA_USERNAME and CAMERA_PASSWORD in .env")
    if code != 200:
        raise ConnectionError(f"Camera answered RTSP status {code} for channel {s['channel']}")
