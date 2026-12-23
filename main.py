"""OmniGuard: Intelligent Home Security System - Main Entry Point"""

import os
import faulthandler
faulthandler.enable()  # crash hone par Python traceback likh de
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch + tensorflow OpenMP clash guard (Mac)
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*sparse_softmax_cross_entropy.*")
import re
import cv2
import time
import queue
import logging
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import signal
import sys
import yaml
import uvicorn
from dotenv import load_dotenv

load_dotenv()

Path("logs").mkdir(exist_ok=True)
Path("evidence").mkdir(exist_ok=True)
Path("data/faces").mkdir(parents=True, exist_ok=True)

# Clean up orphaned temp face files from previous runs
for _f in Path("data").glob("temp_face*.jpg"):
    _f.unlink(missing_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        # tests set OMNIGUARD_LOG_FILE so their fake alerts never land in the real log
        logging.FileHandler(os.environ.get("OMNIGUARD_LOG_FILE", "logs/omniguard.log")),
        logging.StreamHandler(),
    ],
)
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("absl").setLevel(logging.ERROR)
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
logging.getLogger("uvicorn.error").setLevel(logging.CRITICAL)
logger = logging.getLogger(__name__)

# ── Colored detection log helper ─────────────────────────────────────────────
COLORS = {
    "person":  "\033[92m",   # green
    "fire":    "\033[91m",   # red
    "weapon":  "\033[95m",   # magenta
    "alert":   "\033[93m",   # yellow
    "reset":   "\033[0m",
}

from src.camera.camera import Camera
from src.detection.detector import Detector
from src.face_recognition.recognizer import FaceRecognizer
from src.decision_engine.engine import DecisionEngine
from src.decision_engine.event_tracker import EventTracker
from src.decision_engine.identity import IdentityTracker
from src.notifications.notifier import NotificationManager
from src.storage.database import init_db, get_all_authorized_users, add_authorized_user, log_detection, log_alert, set_alert_sent_via, get_detection_stats, backup_db, get_setting, set_setting
from src.dashboard.app import app, setup_default_admin, set_instances, update_current_detections, console_log_enabled, apply_log_level
from src.recording.recorder import Recorder, RecorderGroup
from src.decision_engine.arm_scheduler import ArmScheduler


def camera_configs(config):
    """The cameras to use. New style: a "cameras" list; old style: one "camera" block."""
    cams = [c for c in (config.get("cameras") or []) if c.get("enabled", True)]
    if not cams:
        c = config.get("camera", {})
        cams = [{"name": c.get("name", "Camera"), "source": c.get("source", 0),
                 "fallback_source": c.get("fallback_source")}]
    names = [str(c.get("name", "Camera")).strip().lower() for c in cams]
    if len(set(names)) != len(names):
        raise SystemExit("config/settings.yaml: every camera needs its own name")
    return cams


def load_config():
    config_path = Path("config/settings.yaml")
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def save_evidence(frame, detection_class, camera_name=""):
    """Save evidence image and return path."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    cam = re.sub(r"[^A-Za-z0-9]+", "-", camera_name).strip("-")
    filename = f"{detection_class}_{timestamp}" + (f"_{cam}" if cam else "") + ".jpg"
    path = Path("evidence") / filename
    cv2.imwrite(str(path), frame)
    return str(path)


class CameraState:
    """What the system knows about one camera. Every camera has its own person tracking
    and its own 3-of-5 confirmation; alerts and the event list are shared by all cameras."""

    CONFIRM_WINDOW, CONFIRM_HITS = 5, 3  # fire/weapon must be seen in 3 of the last 5 checks

    def __init__(self, camera):
        self.camera = camera
        self.name = getattr(camera, "name", "Camera")
        self.seq = 0
        self.last_checked_seq = -10 ** 9
        self.detections = []
        self.identities = IdentityTracker()
        self.history = {"fire": deque(maxlen=self.CONFIRM_WINDOW), "weapon": deque(maxlen=self.CONFIRM_WINDOW)}

    def shown_detections(self):
        """Boxes to draw, with the person's name as it is known right now."""
        shown = []
        for det in self.detections:
            det = dict(det)
            if det["class"] == "person":
                det["name"] = self.identities.label_at(det["bbox"])
            shown.append(det)
        return shown


def scaled(detections, sx, sy):
    out = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        out.append({**det, "bbox": [int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)]})
    return out


def surveillance_loop(cameras, detector, face_recognizer, engine, notifier, recorder=None, stop_event=None, dedup_windows=None, detect_every=3):
    """Main surveillance loop for one or more cameras.

    Architecture:
      - Detection thread:       takes the newest frame of each camera in turn and runs the
                                3 YOLO models IN PARALLEL on it (ThreadPoolExecutor)
      - Post-processing thread: face recog + decision engine + DB + notifications (off hot path)
      - Each camera's encoder thread draws the latest boxes on every shown frame (smooth video)
    """
    if not isinstance(cameras, (list, tuple)):
        cameras = [cameras]
    states = [CameraState(c) for c in cameras]
    logger.info("Surveillance loop started for %d camera(s): %s (detect_every=%d).",
                len(states), ", ".join(s.name for s in states), detect_every)

    tracker = EventTracker(dedup_windows)  # shared: one person or fire seen by two cameras = one event
    post_queue = queue.Queue(maxsize=20)

    if stop_event is None:
        stop_event = threading.Event()

    def publish():
        update_current_detections({s.name: s.detections for s in states})

    def recorder_of(st):
        if recorder is None:
            return None
        if hasattr(recorder, "recorders"):  # RecorderGroup: one recorder per camera, same order
            i = states.index(st)
            return recorder.recorders[i] if i < len(recorder.recorders) else None
        return recorder

    for st in states:
        st.camera.overlay = lambda small, sx, sy, st=st: detector.draw_detections(
            small, scaled(st.shown_detections(), sx, sy))
        if recorder_of(st):
            st.camera.add_listener(recorder_of(st).push_frame)

    # ── Shared helper: log + notify after decision ───────────────────────────
    def _process_det(st, frame, det, face_result, h, w):
        tracker.cleanup_expired()
        decision = engine.evaluate(det, face_result, frame_size=(w, h))
        person_name = face_result["name"] if face_result else None
        is_auth = face_result["authorized"] if face_result else False
        severity = decision["threat_level"]

        if severity == "none" and not is_auth:
            return
        if tracker.is_duplicate(det["class"], person_name):
            tracker.update_event(det["class"], det["confidence"], person_name)
            return

        logger.info("Processing detection: camera=%s class=%s severity=%s", st.name, det["class"], severity)

        evidence_path = None
        if is_auth:
            action_taken = "authorized_access"
        elif severity in ("high", "critical"):
            evidence_path = save_evidence(frame, det["class"], st.name if len(states) > 1 else "")
            action_taken = "alert_triggered"
        else:
            action_taken = "logged"

        threat_type = (
            "intrusion" if det["class"] == "person" and not is_auth else
            "fire_hazard" if det["class"] == "fire" else
            "armed_threat" if det["class"] == "weapon" else None
        )

        det_id = log_detection(
            detection_class=det.get("label", det["class"]),  # fire model: "fire" or "smoke"
            confidence=det["confidence"],
            severity=severity if severity != "none" else "info",
            threat_type=threat_type,
            is_authorized=is_auth,
            person_name=person_name,
            in_roi=engine.is_in_roi(det["bbox"], (w, h)),
            bbox=det["bbox"],
            frame_size=(w, h),
            evidence_path=evidence_path,
            action_taken=action_taken,
            camera=st.name,
        )
        tracker.start_event(det["class"], det_id, det["confidence"], person_name, evidence_path)

        rec = recorder_of(st)
        if rec and severity in ("high", "critical") and not is_auth:
            rec.trigger_event(det_id)

        if severity in ("high", "critical") and not is_auth:
            reason = f"{decision['reason']} ({st.name} camera)"
            subject = f"{severity.upper()}: {reason}"
            body = (
                f"Camera: {st.name}\nThreat Type: {threat_type}\nDetection: {det.get('label', det['class'])}\n"
                f"Confidence: {det['confidence']:.2f}\nSeverity: {severity}\n"
                f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\nReason: {decision['reason']}"
            )
            # The alert is always stored for the dashboard; email is added once it is sent
            alert_id = log_alert(det_id, det.get("label", det["class"]), severity, reason, "dashboard")
            notifier.notify_async(
                subject, body, evidence_path,
                on_sent=lambda sent: set_alert_sent_via(alert_id, ",".join(["dashboard", *sent])),
                kind=det.get("label", det["class"]),
            )
            logger.warning("ALERT [%s] %s: %s", severity.upper(), threat_type, reason)
            if console_log_enabled():
                print(f"{COLORS['alert']}[ALERT] {severity.upper()} — {threat_type}: {reason}{COLORS['reset']}", flush=True)

    # ── Post-processing thread (weapon/fire: immediate; person: async face recog) ──
    face_recog_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="face")
    # Face recognition is slower than detection. Without a limit the waiting frames
    # pile up in memory and alerts come late; a skipped person is checked again
    # in the next detection cycle.
    face_slots = threading.BoundedSemaphore(4)

    def _face_job(st, frame, det, people, h, w):
        try:
            face = st.identities.update(det["bbox"], face_recognizer.identify(frame, bbox=det["bbox"], people=people))
            if face is not None:  # None = not sure yet, wait for the next checks
                _process_det(st, frame, det, face, h, w)
        except Exception:
            logger.exception("Face processing failed")
        finally:
            face_slots.release()

    def post_processing_worker():
        while not stop_event.is_set():
            try:
                st, frame, detections, h, w = post_queue.get(timeout=1)
            except queue.Empty:
                continue

            seen = {d["class"] for d in detections}
            for cls in st.history:
                st.history[cls].append(cls in seen)

            people = [d["bbox"] for d in detections if d["class"] == "person"]
            for det in detections:
                if det["class"] in st.history and sum(st.history[det["class"]]) < st.CONFIRM_HITS:
                    continue  # not confirmed yet
                if det["class"] == "person":
                    if face_slots.acquire(blocking=False):
                        face_recog_pool.submit(_face_job, st, frame, det, people, h, w)
                else:
                    _process_det(st, frame, det, None, h, w)

    threading.Thread(target=post_processing_worker, daemon=True, name="post-proc").start()

    def detect(pool, frame):
        if detector._weapon_model_has_person():
            f_pw, f_fire = pool.submit(detector._detect_person_and_weapon, frame), pool.submit(detector._detect_fire, frame)
            persons, weapons = f_pw.result()
            return persons + f_fire.result() + weapons
        f_person = pool.submit(detector._detect_person, frame)
        f_fire = pool.submit(detector._detect_fire, frame)
        f_weapon = pool.submit(detector._detect_weapon, frame)
        return detector.suppress_benign_weapons(f_person.result() + f_fire.result() + f_weapon.result())

    with face_recog_pool, ThreadPoolExecutor(max_workers=3, thread_name_prefix="yolo") as pool:
        while not stop_event.is_set():
            checked = False
            for st in states:  # each camera in turn, so a busy camera cannot block the others
                if stop_event.is_set():
                    break
                seq, frame = st.camera.wait_new_frame(st.seq, timeout=0 if len(states) > 1 else 1.0)
                if frame is None:
                    if not st.camera.connected and st.detections:
                        st.detections = []  # camera offline: nothing is being seen
                        publish()
                    continue
                st.seq = seq
                if seq - st.last_checked_seq < detect_every:
                    continue  # analyse at most every Nth frame of a camera
                st.last_checked_seq = seq
                h, w = frame.shape[:2]
                try:
                    detections = detect(pool, frame)
                except RuntimeError:
                    return
                checked = True
                st.detections = detections
                publish()

                if console_log_enabled():
                    for det in detections:
                        print(f"{COLORS.get(det['class'], '')}[{st.name}] [{det['class'].upper()}]{COLORS['reset']} conf={det['confidence']:.2f}", flush=True)

                try:
                    post_queue.put_nowait((st, frame, detections, h, w))
                except queue.Full:
                    pass
            if not checked and len(states) > 1:
                stop_event.wait(0.01)


def generate_self_signed_cert(cert_path, key_path):
    """Generate a self-signed TLS certificate valid for 10 years."""
    from cryptography import x509
    from cryptography.x509.oid import NameOID
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    import datetime, ipaddress

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, u"OmniGuard")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.utcnow())
        .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName([
            x509.DNSName(u"localhost"),
            x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
        ]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ))
    logger.info("Self-signed TLS certificate generated: %s", cert_path)


def start_backup_scheduler(interval_hours=6, keep_last=7, backup_dir="data/backups"):
    """Background thread: auto-backup DB every interval_hours, keep last N copies."""
    backup_path = Path(backup_dir)
    backup_path.mkdir(parents=True, exist_ok=True)

    def _run():
        while True:
            time.sleep(interval_hours * 3600)
            try:
                import datetime
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                dest = backup_path / f"omniguard_{ts}.db"
                backup_db(dest)
                logger.info("Auto-backup saved: %s", dest)
                # Prune old backups — keep only the most recent `keep_last`
                backups = sorted(backup_path.glob("omniguard_*.db"))
                for old in backups[:-keep_last]:
                    old.unlink()
                    logger.info("Pruned old backup: %s", old)
            except Exception as e:
                logger.error("Auto-backup failed: %s", e)

    threading.Thread(target=_run, daemon=True, name="backup-scheduler").start()
    logger.info("Backup scheduler started (every %dh, keep last %d).", interval_hours, keep_last)


def main():
    logger.info("=" * 50)
    logger.info("OmniGuard - Intelligent Home Security System")
    logger.info("=" * 50)

    # Load configuration
    config = load_config()
    cam_cfg = config.get("camera", {})
    det_cfg = config.get("detection", {})
    roi_cfg = config.get("roi", {})
    engine_cfg = config.get("decision_engine", {})
    backup_cfg = config.get("backup", {})
    rec_cfg = config.get("recording", {})

    # Initialize database
    init_db()
    setup_default_admin()
    logger.info("Database initialized.")

    # Start auto-backup scheduler
    if backup_cfg.get("enabled", True):
        start_backup_scheduler(
            interval_hours=backup_cfg.get("interval_hours", 6),
            keep_last=backup_cfg.get("keep_last", 7),
            backup_dir=backup_cfg.get("backup_dir", "data/backups"),
        )

    # Initialize cameras (laptop webcam, Android phone, Hikvision RTSP: see config/settings.yaml)
    cameras = []
    for c in camera_configs(config):
        cam = Camera(
            source=c.get("source", 0),
            width=cam_cfg.get("resolution", {}).get("width", 1280),
            height=cam_cfg.get("resolution", {}).get("height", 720),
            fallback=c.get("fallback_source"),
            name=str(c.get("name", "Camera")),
        )
        cam.start()  # never raises: a missing camera is retried in the background
        cameras.append(cam)
    camera = cameras[0]

    # Initialize YOLOv8 detector
    detector = Detector(
        model_path=det_cfg.get("model_path", "models/omniguard_yolov8.pt"),
        fire_model_path=det_cfg.get("fire_model_path", "models/fire_detector.pt"),
        weapon_model_path=det_cfg.get("weapon_model_path", "models/weapon_detector.pt"),
        confidence=det_cfg.get("confidence_threshold", 0.5),
        fire_confidence=det_cfg.get("fire_confidence", 0.75),
        weapon_confidence=det_cfg.get("weapon_confidence", 0.75),
    )
    detector.load_model()

    # Initialize face recognition
    face_recognizer = FaceRecognizer(
        faces_dir=config.get("face_recognition", {}).get("known_faces_dir", "data/faces"),
        tolerance=config.get("face_recognition", {}).get("tolerance", 0.6),
    )
    face_recognizer.load_known_faces()
    # Everybody who can be recognised must be visible (and removable) on the Users page
    listed = {u["name"].lower() for u in get_all_authorized_users()}
    for name in face_recognizer.usable_photos():
        if name.lower() not in listed:
            add_authorized_user(name, b"", str(Path("data/faces") / name))

    from deepface import DeepFace
    DeepFace.build_model(os.environ.get("OMNIGUARD_FACE_MODEL", "Facenet512"))
    # Initialize decision engine
    roi_coords = None
    if roi_cfg.get("enabled"):
        c = roi_cfg.get("coordinates", {})
        roi_coords = [c.get("x1", 0), c.get("y1", 0), c.get("x2", 1280), c.get("y2", 720)]

    visitor_cfg = engine_cfg.get("visitor_mode", {})
    engine = DecisionEngine(
        confidence_threshold=det_cfg.get("confidence_threshold", 0.5),
        cooldown_seconds=engine_cfg.get("cooldown_seconds", 30),
        roi_coords=roi_coords,
        visitor_mode=visitor_cfg.get("enabled", False),
        visitor_cooldown=visitor_cfg.get("cooldown_seconds", 120),
    )

    # Initialize notifications
    notifier = NotificationManager(config.get("notifications"))

    # Sync runtime settings from DB (persisted from previous session)
    if get_setting("visitor_mode", "off") == "on":
        engine.set_visitor_mode(True)
    apply_log_level(get_setting("log_level", "INFO"))
    saved_conf = get_setting("confidence_threshold")
    if saved_conf:
        engine.set_confidence(float(saved_conf))
    # Sync notification credentials from DB → env vars
    _notif_map = {
        "smtp_username": "SMTP_USERNAME", "smtp_password": "SMTP_PASSWORD",
        "email_recipient": "EMAIL_RECIPIENT", "smtp_server": "SMTP_SERVER",
        "smtp_port": "SMTP_PORT",
    }
    for db_key, env_key in _notif_map.items():
        val = get_setting(db_key)
        if val:
            os.environ[env_key] = val

    # Initialize recorder
    from src.storage.database import log_recording
    def _on_segment_saved(path, mode, detection_id=None):
        size = path.stat().st_size if path.exists() else 0
        log_recording(path.name, str(path), mode, detection_id, size)

    recorder = RecorderGroup([Recorder(
        recordings_dir=rec_cfg.get("recordings_dir", "data/recordings"),
        mode=get_setting("recording_mode", rec_cfg.get("mode", "off")),
        segment_minutes=rec_cfg.get("segment_minutes", 60),
        retention_days=rec_cfg.get("retention_days", 30),
        pre_event_seconds=rec_cfg.get("pre_event_seconds", 10),
        post_event_seconds=rec_cfg.get("post_event_seconds", 20),
        on_segment_saved=_on_segment_saved,
        name=cam.name if len(cameras) > 1 else "",
    ) for cam in cameras])
    recorder.start()

    stop_event = threading.Event()
    # Mutable container so both _shutdown_all and _watchdog always reference
    # the current live thread, even after a watchdog restart.
    _thread_ref = [None]
    _stopped = threading.Event()
    _uvicorn_server: list = []  # mutable container so the handlers can reference it

    def _shutdown_all():
        """Stop all subsystems in order (safe to call more than once)."""
        if _stopped.is_set():
            return
        _stopped.set()
        logger.info("Shutting down OmniGuard...")
        stop_event.set()
        arm_scheduler.stop()
        recorder.stop()
        face_recognizer.shutdown()
        for cam in cameras:
            cam.stop()
        if _thread_ref[0]:
            _thread_ref[0].join(timeout=5)
        for _f in Path("data").glob("temp_face*.jpg"):
            _f.unlink(missing_ok=True)
        PID_FILE.unlink(missing_ok=True)
        STOP_FILE.unlink(missing_ok=True)
        logger.info("OmniGuard stopped cleanly.")

    def _shutdown_and_exit():
        """Shutdown button on the dashboard: stop everything, then the web server too."""
        _shutdown_all()
        if _uvicorn_server:
            _uvicorn_server[0].should_exit = True

    # Pass instances to dashboard
    arm_scheduler = ArmScheduler(engine, set_setting, get_setting)
    arm_scheduler.start()
    set_instances(camera, detector, engine, face_recognizer, recorder, arm_scheduler,
                  cameras=cameras, shutdown_callback=_shutdown_and_exit)

    def _start_surveillance_thread():
        t = threading.Thread(
            target=surveillance_loop,
            args=(cameras, detector, face_recognizer, engine, notifier),
            kwargs={
                "recorder": recorder,
                "stop_event": stop_event,
                "dedup_windows": engine_cfg.get("dedup_windows"),
                "detect_every": det_cfg.get("detect_every", 3),
            },
            daemon=True,
        )
        t.start()
        _thread_ref[0] = t
        return t

    _start_surveillance_thread()
    logger.info("Surveillance loop running in background.")

    # Watchdog: restart surveillance loop if it crashes silently
    def _watchdog():
        while not stop_event.is_set():
            time.sleep(2)
            if STOP_FILE.exists():
                logger.info("Stop flag detected — initiating graceful shutdown.")
                STOP_FILE.unlink(missing_ok=True)
                _shutdown_all()
                if _uvicorn_server:
                    _uvicorn_server[0].should_exit = True
                return
            if not stop_event.is_set() and not _thread_ref[0].is_alive():
                logger.error("Surveillance loop died unexpectedly — restarting.")
                _start_surveillance_thread()
                logger.info("Surveillance loop restarted.")

    threading.Thread(target=_watchdog, daemon=True, name="watchdog").start()

    # FastAPI lifecycle shutdown (Ctrl+C through uvicorn)
    @app.on_event("shutdown")
    async def _on_shutdown():
        _shutdown_all()

    # OS signal handler (SIGINT / SIGTERM — e.g. kill, systemd stop)
    def _signal_handler(sig, frame):
        logger.info("Signal %s received — initiating graceful shutdown.", sig)
        _shutdown_all()
        if _uvicorn_server:
            _uvicorn_server[0].should_exit = True

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # Start FastAPI dashboard
    dashboard_cfg = config.get("dashboard", {})
    host = dashboard_cfg.get("host", "0.0.0.0")
    port = dashboard_cfg.get("port", 8000)

    ssl_cfg = config.get("ssl", {})
    ssl_enabled = ssl_cfg.get("enabled", False)
    cert_file = Path(ssl_cfg.get("cert_file", "certs/cert.pem"))
    key_file = Path(ssl_cfg.get("key_file", "certs/key.pem"))

    if ssl_enabled and (not cert_file.exists() or not key_file.exists()):
        generate_self_signed_cert(cert_file, key_file)

    logger.info("Dashboard starting at %s://%s:%d", "https" if ssl_enabled else "http", host, port)
    server = uvicorn.Server(uvicorn.Config(
        app, host=host, port=port, log_level="info",
        ssl_certfile=str(cert_file) if ssl_enabled else None,
        ssl_keyfile=str(key_file) if ssl_enabled else None,
    ))
    _uvicorn_server.append(server)
    server.run()


# ── CLI ──────────────────────────────────────────────────────────────────────

PID_FILE  = Path("logs/omniguard.pid")
STOP_FILE = Path("logs/omniguard.stop")


def _write_pid():
    PID_FILE.parent.mkdir(exist_ok=True)
    PID_FILE.write_text(str(os.getpid()))


def _read_pid():
    try:
        return int(PID_FILE.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


def _pid_running(pid):
    """Return True if a process with this PID is alive."""
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError, SystemError):
        return False


def cmd_start():
    pid = _read_pid()
    if pid and _pid_running(pid):
        print(f"OmniGuard is already running (PID {pid}).")
        return
    _write_pid()
    print(f"Starting OmniGuard (PID {os.getpid()})...")
    main()


def cmd_stop(force=False):
    pid = _read_pid()
    if pid is None:
        print("OmniGuard is not running (no PID file).")
        return
    if not _pid_running(pid):
        print(f"No process found for PID {pid} — cleaning up stale PID file.")
        PID_FILE.unlink(missing_ok=True)
        return
    if force:
        print(f"Force-stopping OmniGuard (PID {pid})...")
        if sys.platform == "win32":
            os.system(f"taskkill /F /PID {pid}")
        else:
            os.kill(pid, signal.SIGKILL)
        PID_FILE.unlink(missing_ok=True)
        print("Done.")
        return
    print(f"Stopping OmniGuard (PID {pid})...")
    print(f"Writing stop flag for PID {pid}...")
    STOP_FILE.parent.mkdir(exist_ok=True)
    STOP_FILE.write_text(str(pid))
    for _ in range(30):
        time.sleep(0.5)
        if not _pid_running(pid):
            PID_FILE.unlink(missing_ok=True)
            STOP_FILE.unlink(missing_ok=True)
            print("OmniGuard stopped.")
            return
    print("Process did not exit in time. Force-killing...")
    STOP_FILE.unlink(missing_ok=True)
    if sys.platform == "win32":
        os.system(f"taskkill /F /PID {pid}")
    else:
        os.kill(pid, signal.SIGKILL)
    PID_FILE.unlink(missing_ok=True)
    print("Done.")


def cmd_status():
    pid = _read_pid()
    if pid is None:
        print("OmniGuard: STOPPED (no PID file)")
        return
    if _pid_running(pid):
        print(f"OmniGuard: RUNNING (PID {pid})")
    else:
        print(f"OmniGuard: STOPPED (stale PID {pid})")
        PID_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "start"
    if cmd == "start":
        cmd_start()
    elif cmd == "stop":
        cmd_stop(force="--force" in sys.argv)
    elif cmd == "status":
        cmd_status()
    else:
        print("Usage: python main.py [start|stop [--force]|status]")
        sys.exit(1)
