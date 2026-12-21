"""FastAPI Dashboard for OmniGuard - Web interface."""

import os
import time
import logging
from typing import List
from pathlib import Path
from fastapi import FastAPI, Request, Form, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.sessions import SessionMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import bcrypt

SESSION_TIMEOUT = 30 * 60  # 30 minutes

from src.storage.database import (
    init_db, get_admin, create_admin, get_detections, get_alerts,
    get_all_authorized_users, add_authorized_user, delete_authorized_user,
    get_setting, set_setting, get_detection_stats, get_detections_by_hour,
    delete_detection, delete_all_detections, delete_alert, delete_all_alerts,
    log_activity, get_activity_log, acknowledge_alert, get_unacknowledged_count,
    get_evidence_files, clear_evidence_path, backup_db, restore_db, DB_PATH,
    get_all_admins, delete_admin, update_admin_password,
    get_recordings, delete_recording, get_recording_stats,
)

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="OmniGuard Dashboard")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
_secret = os.getenv("SECRET_KEY")
if not _secret:
    raise RuntimeError("SECRET_KEY not set in .env — refusing to start with insecure session secret")

class SessionTimeoutMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        user = request.session.get("user")
        if user:
            last = request.session.get("last_active", 0)
            if time.time() - last > SESSION_TIMEOUT:
                request.session.clear()
            else:
                request.session["last_active"] = time.time()
        return await call_next(request)

# Middleware is applied in reverse order — SessionMiddleware must be added LAST
# so it runs FIRST (outermost), making session available to SessionTimeoutMiddleware
app.add_middleware(SessionTimeoutMiddleware)
app.add_middleware(SessionMiddleware, secret_key=_secret)

BASE_DIR = Path(__file__).parent
static_dir = BASE_DIR / "static"
if static_dir.exists() and any(static_dir.iterdir()):
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Evidence served via authenticated endpoint, not static mount
evidence_dir = Path(__file__).resolve().parent.parent.parent / "evidence"
evidence_dir.mkdir(exist_ok=True)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))



# Will be set from main.py
camera_instance = None
detector_instance = None
decision_engine_instance = None
face_recognizer_instance = None
recorder_instance = None
current_frame_detections = []  # updated each frame by surveillance loop
arm_scheduler_instance = None
_shutdown_callback = None  # set from main.py to trigger graceful shutdown


def console_log_enabled() -> bool:
    return get_setting("console_log", "on") == "on"


def apply_log_level(level_str: str):
    level = getattr(logging, level_str.upper(), logging.INFO)
    logging.getLogger().handlers[1].setLevel(level)  # StreamHandler is index 1


def set_instances(camera, detector, engine, face_recognizer=None, recorder=None, arm_scheduler=None, shutdown_callback=None):
    global camera_instance, detector_instance, decision_engine_instance, face_recognizer_instance, recorder_instance, arm_scheduler_instance, _shutdown_callback
    camera_instance = camera
    detector_instance = detector
    decision_engine_instance = engine
    face_recognizer_instance = face_recognizer
    recorder_instance = recorder
    arm_scheduler_instance = arm_scheduler
    _shutdown_callback = shutdown_callback


def update_current_detections(detections: list):
    global current_frame_detections
    current_frame_detections = detections


# --- Auth Helpers ---

def get_current_user(request: Request):
    user = request.session.get("user")
    if not user:
        return None
    return user


def require_login(request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(
            status_code=307,
            headers={"Location": "/login"},
            detail="Not authenticated",
        )
    return user


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    stats = get_detection_stats()
    recent = get_detections(limit=5)
    camera_ok = camera_instance is not None and camera_instance.connected
    visitor_mode = get_setting("visitor_mode", "off")
    return templates.TemplateResponse("index.html", {
        "request": request,
        "user": user,
        "stats": stats,
        "recent": recent,
        "camera_ok": camera_ok,
        "visitor_mode": visitor_mode,
    })


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@app.post("/login")
@limiter.limit("5/minute")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    admin = get_admin(username)
    if not admin or not bcrypt.checkpw(password.encode(), admin["password_hash"].encode()):
        log_activity(username, "login_failed", "Invalid credentials", request.client.host)
        return templates.TemplateResponse("login.html", {"request": request, "error": "Invalid credentials"})
    request.session["user"] = username
    request.session["last_active"] = time.time()
    log_activity(username, "login", "Successful login", request.client.host)
    return RedirectResponse(url="/", status_code=302)


@app.get("/logout")
async def logout(request: Request):
    user = request.session.get("user", "unknown")
    log_activity(user, "logout", None, request.client.host)
    request.session.clear()
    return RedirectResponse(url="/login", status_code=302)


# --- Evidence (authenticated) ---

@app.get("/evidence/{filename}")
async def serve_evidence(filename: str, request: Request):
    require_login(request)
    file_path = evidence_dir / filename
    if not file_path.exists() or not file_path.resolve().is_relative_to(evidence_dir.resolve()):
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(str(file_path))


# --- Live Feed ---

@app.get("/live", response_class=HTMLResponse)
async def live_page(request: Request):
    require_login(request)
    return templates.TemplateResponse("live.html", {"request": request})


@app.get("/video_feed")
async def video_feed(request: Request):
    require_login(request)
    if camera_instance is None:
        raise HTTPException(status_code=503, detail="Camera not available")
    return StreamingResponse(
        camera_instance.generate_frames_async(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# --- Alert History ---

@app.get("/alerts", response_class=HTMLResponse)
async def alerts_page(request: Request):
    require_login(request)
    records = get_alerts(limit=100)
    return templates.TemplateResponse("alerts.html", {"request": request, "alerts": records})


@app.post("/alerts/delete/{alert_id}")
async def remove_alert(request: Request, alert_id: int, admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    delete_alert(alert_id)
    return RedirectResponse(url="/alerts", status_code=302)


@app.post("/alerts/clear")
async def clear_alerts(request: Request, admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    delete_all_alerts()
    return RedirectResponse(url="/alerts", status_code=302)


# --- Detection History ---

@app.get("/detections", response_class=HTMLResponse)
async def detections_page(request: Request, severity: str = None, detection_class: str = None):
    require_login(request)
    records = get_detections(limit=100, severity=severity or None, detection_class=detection_class or None)
    stats = get_detection_stats()
    return templates.TemplateResponse("detections.html", {
        "request": request,
        "detections": records,
        "stats": stats,
        "filter_severity": severity or "",
        "filter_class": detection_class or "",
    })


@app.post("/detections/delete/{detection_id}")
async def remove_detection(request: Request, detection_id: int, admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    delete_detection(detection_id)
    return RedirectResponse(url="/detections", status_code=302)


@app.post("/detections/clear")
async def clear_detections(request: Request, admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    delete_all_detections()
    return RedirectResponse(url="/detections", status_code=302)


# --- Authorized Users ---

@app.get("/users", response_class=HTMLResponse)
async def users_page(request: Request):
    require_login(request)
    users = get_all_authorized_users()
    project_root = Path(__file__).resolve().parent.parent.parent
    users_with_count = []
    seen_names = set()
    for u in users:
        user_dict = dict(u)
        name = user_dict["name"].strip()
        if name in seen_names:
            continue
        seen_names.add(name)
        user_dict["name"] = name
        face_dir = project_root / "data" / "faces" / name
        try:
            if face_dir.exists():
                user_dict["photo_count"] = len([f for f in face_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
            else:
                user_dict["photo_count"] = 0
        except OSError:
            user_dict["photo_count"] = 0
        users_with_count.append(user_dict)
    return templates.TemplateResponse("users.html", {"request": request, "users": users_with_count})


ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _validate_image(photo: UploadFile) -> bool:
    ext = Path(photo.filename).suffix.lower()
    return photo.content_type in ALLOWED_IMAGE_TYPES and ext in ALLOWED_IMAGE_EXTS


@app.post("/users/add")
async def add_user(request: Request, name: str = Form(...), photos: List[UploadFile] = File(...)):
    require_login(request)
    name = name.strip()
    # Sanitize name: allow only alphanumeric, spaces, hyphens, underscores
    import re
    if not re.match(r'^[\w\s\-]+$', name) or '..' in name or '/' in name or '\\' in name:
        raise HTTPException(status_code=400, detail="Invalid name — only letters, numbers, spaces, hyphens and underscores are allowed.")
    for photo in photos:
        if not _validate_image(photo):
            raise HTTPException(status_code=400, detail=f"Invalid file '{photo.filename}' — only JPEG/PNG/WebP images allowed.")
    project_root = Path(__file__).resolve().parent.parent.parent
    faces_dir = project_root / "data" / "faces" / name
    faces_dir.mkdir(parents=True, exist_ok=True)
    for photo in photos:
        file_path = faces_dir / Path(photo.filename).name
        file_path.write_bytes(await photo.read())
    add_authorized_user(name, b"", str(faces_dir))
    if face_recognizer_instance:
        face_recognizer_instance.load_known_faces()
    return RedirectResponse(url="/users", status_code=302)


@app.post("/users/add_photo/{name}")
async def add_photo_to_user(request: Request, name: str, photos: List[UploadFile] = File(...)):
    require_login(request)
    name = name.strip()
    for photo in photos:
        if not _validate_image(photo):
            raise HTTPException(status_code=400, detail=f"Invalid file '{photo.filename}' — only JPEG/PNG/WebP images allowed.")
    project_root = Path(__file__).resolve().parent.parent.parent
    faces_dir = project_root / "data" / "faces" / name
    faces_dir.mkdir(parents=True, exist_ok=True)
    for photo in photos:
        file_path = faces_dir / Path(photo.filename).name
        file_path.write_bytes(await photo.read())
    if face_recognizer_instance:
        face_recognizer_instance.load_known_faces()
    return RedirectResponse(url="/users", status_code=302)


@app.post("/users/capture")
async def capture_user(request: Request, name: str = Form(...)):
    require_login(request)
    name = name.strip()
    if camera_instance is None:
        raise HTTPException(status_code=503, detail="Camera not available")

    import cv2
    import time

    frame = camera_instance.read_frame()
    if frame is None:
        raise HTTPException(status_code=500, detail="Failed to capture frame")

    project_root = Path(__file__).resolve().parent.parent.parent
    faces_dir = project_root / "data" / "faces" / name
    faces_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{name}_{int(time.time())}.jpg"
    file_path = faces_dir / filename
    cv2.imwrite(str(file_path), frame)

    add_authorized_user(name, b"", str(file_path))
    if face_recognizer_instance:
        face_recognizer_instance.load_known_faces()
    return RedirectResponse(url="/users", status_code=302)


@app.post("/users/delete/{user_id}")
async def remove_user(request: Request, user_id: int):
    require_login(request)
    delete_authorized_user(user_id)
    return RedirectResponse(url="/users", status_code=302)


# --- Settings ---

@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    require_login(request)
    visitor_mode = get_setting("visitor_mode", "off")
    confidence = get_setting("confidence_threshold", "0.5")
    roi_enabled = False
    roi_coords = None
    model_info = "yolov8n.pt (COCO fallback)"
    if decision_engine_instance:
        roi_enabled = decision_engine_instance.roi_coords is not None
        roi_coords = decision_engine_instance.roi_coords
    if detector_instance and detector_instance.model is not None:
        custom = Path(detector_instance.model_path).exists()
        model_info = (
            f"{detector_instance.model_path} | fire: {detector_instance.fire_model_path} | weapon: {detector_instance.weapon_model_path}"
            if custom else
            f"yolov8n.pt (COCO) | fire: {detector_instance.fire_model_path} | weapon: {detector_instance.weapon_model_path}"
        )
    # Scan models/ for available .pt files
    models_dir = Path(__file__).resolve().parent.parent.parent / "models"
    available_models = sorted([f.name for f in models_dir.glob("*.pt")])
    fire_model_classes = list(detector_instance.fire_model.names.values()) if detector_instance and detector_instance.fire_model else []
    weapon_model_classes = list(detector_instance.weapon_model.names.values()) if detector_instance and detector_instance.weapon_model else []
    person_model_classes = list(detector_instance.weapon_model.names.values()) if detector_instance and detector_instance._weapon_model_has_person() else list(detector_instance.model.names.values()) if detector_instance and detector_instance.model else []
    current_person_model = Path(detector_instance.weapon_model_path).name if detector_instance and detector_instance._weapon_model_has_person() else Path(detector_instance.model_path).name if detector_instance else ""
    return templates.TemplateResponse("settings.html", {
        "request": request,
        "visitor_mode": visitor_mode,
        "confidence": confidence,
        "roi_enabled": roi_enabled,
        "roi_coords": roi_coords,
        "model_info": model_info,
        "available_models": available_models,
        "current_fire_model": Path(detector_instance.fire_model_path).name if detector_instance else "",
        "current_weapon_model": Path(detector_instance.weapon_model_path).name if detector_instance else "",
        "current_person_model": current_person_model,
        "fire_model_classes": fire_model_classes,
        "weapon_model_classes": weapon_model_classes,
        "person_model_classes": person_model_classes,
        # Email
        "smtp_username": get_setting("smtp_username", ""),
        "smtp_password": get_setting("smtp_password", ""),
        "email_recipient": get_setting("email_recipient", ""),
        "smtp_server": get_setting("smtp_server", "smtp.gmail.com"),
        "smtp_port": get_setting("smtp_port", "587"),
        # SMS
        "twilio_sid": get_setting("twilio_sid", ""),
        "twilio_token": get_setting("twilio_token", ""),
        "twilio_from": get_setting("twilio_from", ""),
        "twilio_to": get_setting("twilio_to", ""),
        "camera_source": get_setting("camera_source", str(camera_instance.source if camera_instance else 0)),
        "console_log": get_setting("console_log", "on"),
        "log_level": get_setting("log_level", "INFO"),
        "schedule_enabled":              get_setting("schedule_enabled", "off"),
        "schedule_arm_time":             get_setting("schedule_arm_time", "22:00"),
        "schedule_disarm_time":          get_setting("schedule_disarm_time", "07:00"),
        "schedule_arm_time_weekend":     get_setting("schedule_arm_time_weekend", "23:00"),
        "schedule_disarm_time_weekend":  get_setting("schedule_disarm_time_weekend", "08:00"),
    })


@app.post("/settings/update")
async def update_settings(request: Request,
                          visitor_mode: str = Form("off"),
                          confidence: str = Form("0.5"),
                          console_log: str = Form("off"),
                          log_level: str = Form("INFO"),
                          smtp_username: str = Form(""),
                          smtp_password: str = Form(""),
                          email_recipient: str = Form(""),
                          smtp_server: str = Form("smtp.gmail.com"),
                          smtp_port: str = Form("587"),
                          twilio_sid: str = Form(""),
                          twilio_token: str = Form(""),
                          twilio_from: str = Form(""),
                          twilio_to: str = Form("")):
    require_login(request)
    set_setting("visitor_mode", visitor_mode)
    set_setting("confidence_threshold", confidence)
    set_setting("console_log", console_log)
    set_setting("log_level", log_level)
    apply_log_level(log_level)
    set_setting("smtp_username", smtp_username)
    set_setting("smtp_password", smtp_password)
    set_setting("email_recipient", email_recipient)
    set_setting("smtp_server", smtp_server)
    set_setting("smtp_port", smtp_port)
    set_setting("twilio_sid", twilio_sid)
    set_setting("twilio_token", twilio_token)
    set_setting("twilio_from", twilio_from)
    set_setting("twilio_to", twilio_to)

    if decision_engine_instance:
        decision_engine_instance.set_visitor_mode(visitor_mode == "on")
        try:
            decision_engine_instance.set_confidence(float(confidence))
        except ValueError:
            pass

    # Apply notification settings to running notifier instances
    import os
    if smtp_username: os.environ["SMTP_USERNAME"] = smtp_username
    if smtp_password: os.environ["SMTP_PASSWORD"] = smtp_password
    if email_recipient: os.environ["EMAIL_RECIPIENT"] = email_recipient
    if smtp_server: os.environ["SMTP_SERVER"] = smtp_server
    if smtp_port: os.environ["SMTP_PORT"] = smtp_port
    if twilio_sid: os.environ["TWILIO_ACCOUNT_SID"] = twilio_sid
    if twilio_token: os.environ["TWILIO_AUTH_TOKEN"] = twilio_token
    if twilio_from: os.environ["TWILIO_PHONE_FROM"] = twilio_from
    if twilio_to: os.environ["TWILIO_PHONE_TO"] = twilio_to

    return RedirectResponse(url="/settings", status_code=302)


# --- Test Notifications ---

@app.post("/settings/test_email")
async def test_email(request: Request):
    user = require_login(request)
    from src.notifications.notifier import EmailNotifier
    notifier = EmailNotifier()
    ok = notifier.send("OmniGuard Test", "This is a test email from OmniGuard dashboard.")
    log_activity(user, "test_email", "success" if ok else "failed", request.client.host)
    return JSONResponse({"success": ok, "message": "Email sent successfully!" if ok else "Failed — check SMTP credentials."})


@app.post("/settings/test_sms")
async def test_sms(request: Request):
    user = require_login(request)
    from src.notifications.notifier import SMSNotifier
    notifier = SMSNotifier()
    ok = notifier.send("OmniGuard test SMS from dashboard.")
    log_activity(user, "test_sms", "success" if ok else "failed", request.client.host)
    return JSONResponse({"success": ok, "message": "SMS sent successfully!" if ok else "Failed — check Twilio credentials."})


# --- Camera Source ---

@app.post("/settings/camera")
async def update_camera(request: Request, camera_source: str = Form(...)):
    user = require_login(request)
    source = int(camera_source) if camera_source.isdigit() else camera_source
    if camera_instance:
        camera_instance.stop()
        camera_instance.source = source
        camera_instance.start()
    set_setting("camera_source", str(camera_source))
    log_activity(user, "camera_change", f"source={camera_source}", request.client.host)
    return RedirectResponse(url="/settings", status_code=302)


# --- Activity Log ---

@app.get("/activity", response_class=HTMLResponse)
async def activity_page(request: Request):
    require_login(request)
    logs = get_activity_log(limit=200)
    return templates.TemplateResponse("activity.html", {"request": request, "logs": logs})


# --- Alert Acknowledgement ---

@app.post("/alerts/acknowledge/{alert_id}")
async def ack_alert(request: Request, alert_id: int):
    user = require_login(request)
    acknowledge_alert(alert_id)
    log_activity(user, "acknowledge_alert", f"alert_id={alert_id}", request.client.host)
    return RedirectResponse(url="/alerts", status_code=302)


# --- Evidence Management ---

@app.get("/evidence-manager", response_class=HTMLResponse)
async def evidence_manager(request: Request):
    require_login(request)
    files = get_evidence_files()
    total_size = 0
    file_list = []
    for row in files:
        p = Path(row["evidence_path"]) if row["evidence_path"] else None
        size = p.stat().st_size if p and p.exists() else 0
        total_size += size
        file_list.append({"id": row["id"], "path": row["evidence_path"],
                          "filename": p.name if p else "", "size_kb": round(size/1024, 1),
                          "timestamp": row["timestamp"]})
    return templates.TemplateResponse("evidence_manager.html", {
        "request": request, "files": file_list,
        "total_size_mb": round(total_size / 1024 / 1024, 2),
        "total_count": len(file_list),
    })


@app.post("/evidence/delete/{detection_id}")
async def delete_evidence_file(request: Request, detection_id: int, admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    files = get_evidence_files()
    for row in files:
        if row["id"] == detection_id and row["evidence_path"]:
            Path(row["evidence_path"]).unlink(missing_ok=True)
            clear_evidence_path(detection_id)
            log_activity(user, "delete_evidence", row["evidence_path"], request.client.host)
            break
    return RedirectResponse(url="/evidence-manager", status_code=302)


@app.post("/evidence/clear-all")
async def clear_all_evidence(request: Request, admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    for row in get_evidence_files():
        if row["evidence_path"]:
            Path(row["evidence_path"]).unlink(missing_ok=True)
            clear_evidence_path(row["id"])
    log_activity(user, "clear_all_evidence", None, request.client.host)
    return RedirectResponse(url="/evidence-manager", status_code=302)


# --- Export CSV ---

@app.get("/detections/export")
async def export_detections(request: Request):
    user = require_login(request)
    import csv, io
    records = get_detections(limit=10000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id","event_id","class","confidence","max_confidence","severity",
                     "threat_type","is_authorized","person_name","in_roi",
                     "action_taken","evidence_path","first_seen","last_seen","timestamp"])
    for r in records:
        writer.writerow([r["id"],r["event_id"],r["detection_class"],r["confidence"],
                         r["max_confidence"],r["severity"],r["threat_type"],r["is_authorized"],
                         r["person_name"],r["in_roi"],r["action_taken"],r["evidence_path"],
                         r["first_seen"],r["last_seen"],r["timestamp"]])
    log_activity(user, "export_csv", f"{len(records)} records", request.client.host)
    from fastapi.responses import StreamingResponse as SR
    return SR(iter([output.getvalue()]), media_type="text/csv",
              headers={"Content-Disposition": "attachment; filename=detections.csv"})


# --- System Health API ---

@app.get("/api/current-detections")
async def current_detections_api(request: Request):
    require_login(request)
    counts = {"person": 0, "fire": 0, "weapon": 0}
    for det in current_frame_detections:
        cls = det.get("class")
        if cls in counts:
            counts[cls] += 1
    return JSONResponse(counts)


@app.get("/api/health")
async def system_health(request: Request):
    require_login(request)
    import psutil
    disk = psutil.disk_usage(".")
    rec_stats = get_recording_stats()
    retention_days = int(get_setting("recording_retention_days", "30"))
    # Estimate achievable retention based on free disk vs current recording rate
    disk_warning = None
    if rec_stats["total_bytes"] > 0 and rec_stats["count"] > 0:
        import datetime
        conn_rows = get_recordings(limit=1000)
        if len(conn_rows) >= 2:
            oldest = conn_rows[-1]["started_at"]
            newest = conn_rows[0]["started_at"]
            try:
                fmt = "%Y-%m-%d %H:%M:%S"
                span_days = max((datetime.datetime.strptime(newest, fmt) - datetime.datetime.strptime(oldest, fmt)).days, 1)
                bytes_per_day = rec_stats["total_bytes"] / span_days
                achievable_days = int(disk.free / bytes_per_day) if bytes_per_day > 0 else retention_days
                if achievable_days < retention_days:
                    disk_warning = f"Only {achievable_days}d retention possible (configured: {retention_days}d) — free up disk space"
            except Exception:
                pass
    return JSONResponse({
        "cpu": psutil.cpu_percent(interval=0.1),
        "ram": psutil.virtual_memory().percent,
        "disk": disk.percent,
        "camera": camera_instance.connected if camera_instance else False,
        "unacked_alerts": get_unacknowledged_count(),
        "visitor_mode": decision_engine_instance.visitor_mode if decision_engine_instance else (get_setting("visitor_mode", "off") == "on"),
        "recording_mode": recorder_instance.mode if recorder_instance else get_setting("recording_mode", "off"),
        "disk_warning": disk_warning,
    })


@app.post("/api/mode")
async def toggle_mode(request: Request, mode: str = Form(...)):
    """Instant armed/visitor mode toggle from dashboard."""
    require_login(request)
    if mode not in ("on", "off"):
        raise HTTPException(status_code=400, detail="mode must be 'on' or 'off'")
    set_setting("visitor_mode", mode)
    if decision_engine_instance:
        decision_engine_instance.set_visitor_mode(mode == "on")
    if arm_scheduler_instance:
        arm_scheduler_instance.set_manual_override()
    return JSONResponse({"visitor_mode": mode})


# --- Chart Data API ---

@app.get("/api/chart")
async def chart_data(request: Request):
    require_login(request)
    return JSONResponse(get_detections_by_hour())


# --- ROI Editor ---

@app.get("/video_feed_snapshot")
async def video_feed_snapshot(request: Request):
    require_login(request)
    if camera_instance is None:
        raise HTTPException(status_code=503, detail="Camera not available")
    frame = camera_instance.read_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="No frame available")
    import cv2
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return StreamingResponse(iter([buf.tobytes()]), media_type="image/jpeg")


@app.get("/roi-editor", response_class=HTMLResponse)
async def roi_editor(request: Request):
    require_login(request)
    roi = decision_engine_instance.roi_coords if decision_engine_instance else None
    return templates.TemplateResponse("roi_editor.html", {"request": request, "roi_coords": roi})


@app.post("/roi-editor/save")
async def save_roi(request: Request, x1: int = Form(...), y1: int = Form(...),
                   x2: int = Form(...), y2: int = Form(...)):
    user = require_login(request)
    if decision_engine_instance:
        decision_engine_instance.set_roi([x1, y1, x2, y2])
    set_setting("roi_x1", str(x1)); set_setting("roi_y1", str(y1))
    set_setting("roi_x2", str(x2)); set_setting("roi_y2", str(y2))
    log_activity(user, "roi_update", f"[{x1},{y1},{x2},{y2}]", request.client.host)
    return RedirectResponse(url="/settings", status_code=302)


# --- Help / Docs ---

@app.get("/help", response_class=HTMLResponse)
async def help_page(request: Request):
    require_login(request)
    return templates.TemplateResponse("help.html", {"request": request})


# --- Admin User Management ---

@app.get("/admin-users", response_class=HTMLResponse)
async def admin_users_page(request: Request):
    require_login(request)
    admins = get_all_admins()
    return templates.TemplateResponse("admin_users.html", {"request": request, "admins": admins})


@app.post("/admin-users/add")
async def add_admin_user(request: Request, new_username: str = Form(...),
                         new_password: str = Form(...), admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    if get_admin(new_username):
        raise HTTPException(status_code=400, detail="Username already exists")
    hashed = bcrypt.hashpw(new_password.encode(), bcrypt.gensalt()).decode()
    create_admin(new_username, hashed)
    log_activity(user, "add_admin", new_username, request.client.host)
    return RedirectResponse(url="/admin-users", status_code=302)


@app.post("/admin-users/delete/{admin_id}")
async def remove_admin_user(request: Request, admin_id: int, admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    all_admins = get_all_admins()
    if len(all_admins) <= 1:
        raise HTTPException(status_code=400, detail="Cannot delete the last admin account")
    target = next((a for a in all_admins if a["id"] == admin_id), None)
    if target and target["username"] == user:
        raise HTTPException(status_code=400, detail="Cannot delete your own account")
    delete_admin(admin_id)
    log_activity(user, "delete_admin", f"id={admin_id}", request.client.host)
    return RedirectResponse(url="/admin-users", status_code=302)


@app.post("/admin-users/change-password")
async def change_password(request: Request, current_password: str = Form(...),
                          new_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(current_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Current password incorrect")
    hashed = bcrypt.hashpw(new_password.encode(), bcrypt.gensalt()).decode()
    update_admin_password(user, hashed)
    log_activity(user, "change_password", None, request.client.host)
    return RedirectResponse(url="/admin-users", status_code=302)


# --- Backup / Restore ---

@app.get("/admin/backup")
async def download_backup(request: Request):
    user = require_login(request)
    import tempfile, datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tmp = Path(tempfile.mktemp(suffix=f"_omniguard_{ts}.db"))
    backup_db(tmp)
    log_activity(user, "db_backup", str(tmp.name), request.client.host)
    def _stream():
        with open(tmp, "rb") as f:
            yield from f
        tmp.unlink(missing_ok=True)
    return StreamingResponse(_stream(), media_type="application/octet-stream",
                             headers={"Content-Disposition": f"attachment; filename=omniguard_{ts}.db"})


@app.post("/admin/restore")
async def upload_restore(request: Request, backup_file: UploadFile = File(...),
                         admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    import tempfile
    tmp = Path(tempfile.mktemp(suffix=".db"))
    tmp.write_bytes(await backup_file.read())
    # Validate it's a real SQLite file
    if tmp.read_bytes()[:16] != b"SQLite format 3\x00":
        tmp.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Not a valid SQLite database")
    restore_db(tmp)
    tmp.unlink(missing_ok=True)
    log_activity(user, "db_restore", backup_file.filename, request.client.host)
    return RedirectResponse(url="/settings", status_code=302)


# --- Recordings ---

@app.get("/recordings", response_class=HTMLResponse)
async def recordings_page(request: Request, mode: str = None):
    require_login(request)
    recs = get_recordings(limit=200, mode=mode or None)
    stats = get_recording_stats()
    import psutil
    disk = psutil.disk_usage(".")
    return templates.TemplateResponse("recordings.html", {
        "request": request,
        "recordings": recs,
        "stats": stats,
        "filter_mode": mode or "",
        "recording_mode": recorder_instance.mode if recorder_instance else get_setting("recording_mode", "off"),
        "disk_free_gb": round(disk.free / 1e9, 1),
        "disk_percent": disk.percent,
        "retention_days": get_setting("recording_retention_days", "30"),
    })


@app.get("/recordings/thumbnail/{recording_id}")
async def recording_thumbnail(request: Request, recording_id: int):
    require_login(request)
    recs = get_recordings(limit=10000)
    rec = next((r for r in recs if r["id"] == recording_id), None)
    if not rec:
        raise HTTPException(status_code=404)
    video_path = Path(rec["filepath"])
    thumb = video_path.with_suffix(".jpg")
    # Generate on-demand if missing but video exists
    if not thumb.exists() and video_path.exists():
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
        ret, frame = cap.read()
        cap.release()
        if ret:
            cv2.imwrite(str(thumb), frame)
    if not thumb.exists():
        raise HTTPException(status_code=404)
    return FileResponse(str(thumb), media_type="image/jpeg")


@app.get("/recordings/play/{recording_id}")
async def play_recording(request: Request, recording_id: int):
    """Stream video file with range request support for seeking."""
    require_login(request)
    recs = get_recordings(limit=10000)
    rec = next((r for r in recs if r["id"] == recording_id), None)
    if not rec:
        raise HTTPException(status_code=404, detail="Recording not found")
    path = Path(rec["filepath"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found on disk")

    mime = "video/mp4" if path.suffix.lower() == ".mp4" else "video/x-msvideo"
    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if range_header:
        start, end = range_header.replace("bytes=", "").split("-")
        start = int(start)
        end = int(end) if end else file_size - 1
        chunk_size = end - start + 1

        def _stream():
            with open(path, "rb") as f:
                f.seek(start)
                remaining = chunk_size
                while remaining > 0:
                    data = f.read(min(65536, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        return StreamingResponse(
            _stream(), status_code=206, media_type=mime,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(chunk_size),
            },
        )

    def _full_stream():
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                yield chunk

    return StreamingResponse(
        _full_stream(), media_type=mime,
        headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
    )


@app.post("/recordings/delete/{recording_id}")
async def remove_recording(request: Request, recording_id: int, admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    delete_recording(recording_id)
    log_activity(user, "delete_recording", f"id={recording_id}", request.client.host)
    return RedirectResponse(url="/recordings", status_code=302)


@app.post("/api/recording-mode")
async def set_recording_mode(request: Request, mode: str = Form(...)):
    require_login(request)
    if mode not in ("off", "continuous", "event"):
        raise HTTPException(status_code=400, detail="Invalid mode")
    set_setting("recording_mode", mode)
    if recorder_instance:
        recorder_instance.set_mode(mode)
    return JSONResponse({"recording_mode": mode})


@app.post("/api/recording-retention")
async def set_recording_retention(request: Request, days: int = Form(...)):
    require_login(request)
    if days < 1 or days > 365:
        raise HTTPException(status_code=400, detail="Days must be 1-365")
    set_setting("recording_retention_days", str(days))
    if recorder_instance:
        recorder_instance.retention_days = days
    return JSONResponse({"retention_days": days})


# --- Shutdown ---

@app.post("/api/shutdown")
async def shutdown(request: Request, admin_password: str = Form(...)):
    user = require_login(request)
    admin = get_admin(user)
    if not admin or not bcrypt.checkpw(admin_password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=403, detail="Invalid admin password")
    log_activity(user, "shutdown", "Graceful shutdown requested", request.client.host)
    logger.info("Shutdown requested by user '%s' via dashboard.", user)
    if _shutdown_callback:
        import threading
        threading.Thread(target=_shutdown_callback, daemon=True).start()
    return JSONResponse({"message": "Shutting down..."})


# --- Arm Schedule ---

@app.post("/api/arm-schedule")
async def update_arm_schedule(request: Request,
                               schedule_enabled: str = Form("off"),
                               schedule_arm_time: str = Form("22:00"),
                               schedule_disarm_time: str = Form("07:00"),
                               schedule_arm_time_weekend: str = Form("23:00"),
                               schedule_disarm_time_weekend: str = Form("08:00")):
    require_login(request)
    set_setting("schedule_enabled",             schedule_enabled)
    set_setting("schedule_arm_time",            schedule_arm_time)
    set_setting("schedule_disarm_time",         schedule_disarm_time)
    set_setting("schedule_arm_time_weekend",    schedule_arm_time_weekend)
    set_setting("schedule_disarm_time_weekend", schedule_disarm_time_weekend)
    return RedirectResponse(url="/settings", status_code=302)


# --- Model Swap ---

@app.post("/api/model-swap")
async def model_swap(request: Request, model_type: str = Form(...), model_name: str = Form(...)):
    user = require_login(request)
    if model_type not in ("fire", "weapon", "person"):
        raise HTTPException(status_code=400, detail="model_type must be 'fire', 'weapon' or 'person'")
    models_dir = Path(__file__).resolve().parent.parent.parent / "models"
    model_path = models_dir / model_name
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"{model_name} not found in models/")
    if not detector_instance:
        raise HTTPException(status_code=503, detail="Detector not available")
    try:
        if model_type == "fire":
            detector_instance.reload_fire_model(str(model_path))
            set_setting("fire_model", model_name)
            classes = list(detector_instance.fire_model.names.values())
        elif model_type == "weapon":
            detector_instance.reload_weapon_model(str(model_path))
            set_setting("weapon_model", model_name)
            classes = list(detector_instance.weapon_model.names.values())
        else:
            detector_instance.reload_person_model(str(model_path))
            set_setting("person_model", model_name)
            classes = list(detector_instance.model.names.values())
        log_activity(user, f"model_swap_{model_type}", model_name, request.client.host)
        return JSONResponse({"success": True, "model": model_name, "classes": classes})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




def setup_default_admin():
    username = os.getenv("ADMIN_USERNAME", "admin")
    password = os.getenv("ADMIN_PASSWORD")
    if not password:
        raise RuntimeError("ADMIN_PASSWORD not set in .env")
    if get_admin(username):
        return  # already exists, never overwrite
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    create_admin(username, hashed)
