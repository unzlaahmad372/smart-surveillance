"""FastAPI Dashboard for OmniGuard - Web interface."""

import os
import re
import time
import logging
import threading
from typing import List
from pathlib import Path
from fastapi import FastAPI, Request, Form, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse, FileResponse, JSONResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.sessions import SessionMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import bcrypt

from src.camera.hikvision import mask_url
from src.decision_engine.engine import ROI_REF_SIZE

logger = logging.getLogger(__name__)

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
camera_instance = None   # the first camera (user photo capture, ROI editor, camera setting)
cameras_instance = []    # all cameras
detector_instance = None
decision_engine_instance = None
face_recognizer_instance = None
recorder_instance = None
current_frame_detections = {}  # {camera name: detections}, updated by the surveillance loop
arm_scheduler_instance = None
_shutdown_callback = None  # set from main.py to trigger graceful shutdown


def console_log_enabled() -> bool:
    return get_setting("console_log", "on") == "on"


def apply_log_level(level_str: str):
    level = getattr(logging, level_str.upper(), logging.INFO)
    logging.getLogger().handlers[1].setLevel(level)  # StreamHandler is index 1


def set_instances(camera, detector, engine, face_recognizer=None, recorder=None, arm_scheduler=None,
                  cameras=None, shutdown_callback=None):
    global cameras_instance, _shutdown_callback
    cameras_instance = list(cameras) if cameras else ([camera] if camera else [])
    global camera_instance, detector_instance, decision_engine_instance, face_recognizer_instance, recorder_instance, arm_scheduler_instance
    camera_instance = camera
    detector_instance = detector
    decision_engine_instance = engine
    face_recognizer_instance = face_recognizer
    recorder_instance = recorder
    arm_scheduler_instance = arm_scheduler
    _shutdown_callback = shutdown_callback


def update_current_detections(detections):
    """{camera name: detections}; a plain list means one camera."""
    global current_frame_detections
    current_frame_detections = detections if isinstance(detections, dict) else {"Camera": detections}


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
    camera_ok = any(c.connected for c in cameras_instance)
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
    return templates.TemplateResponse("live.html", {"request": request,
                                                    "cameras": [c.name for c in cameras_instance]})


@app.get("/video_feed")
async def video_feed(request: Request, cam: int = 0):
    require_login(request)
    if not 0 <= cam < len(cameras_instance):
        raise HTTPException(status_code=503, detail="Camera not available")
    return StreamingResponse(
        cameras_instance[cam].generate_frames_async(),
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
    usable = face_recognizer_instance.usable_photos() if face_recognizer_instance else {}
    usable = {k.lower(): v for k, v in usable.items()}
    seen_names = set()
    for u in users:
        user_dict = dict(u)
        name = user_dict["name"].strip()
        if name.lower() in seen_names:
            continue
        seen_names.add(name.lower())
        user_dict["usable"] = usable.get(name.lower(), 0)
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
    return templates.TemplateResponse("users.html", {"request": request, "users": users_with_count,
                                                     "message": request.session.pop("users_message", None)})


MAX_PHOTO_BYTES = 15 * 1024 * 1024


def person_folder(name: str):
    """Return (clean name, photo folder). Rejects names that could leave data/faces."""
    name = name.strip()
    if not re.fullmatch(r"[\w][\w .'-]{0,59}", name):
        raise HTTPException(status_code=400, detail="Use only letters, numbers and spaces in the name")
    return name, Path(__file__).resolve().parent.parent.parent / "data" / "faces" / name


async def save_photos(faces_dir: Path, photos: List[UploadFile]):
    """Save photos only if every file really is a JPG or PNG picture."""
    import cv2
    import numpy as np
    checked = []
    for photo in photos:
        data = await photo.read(MAX_PHOTO_BYTES + 1)
        filename = Path(photo.filename or "").name  # strip any directory components
        is_picture = (
            Path(filename).suffix.lower() in (".jpg", ".jpeg", ".png")
            and 0 < len(data) <= MAX_PHOTO_BYTES
            and cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is not None
        )
        if not is_picture:
            raise HTTPException(status_code=400, detail=f"{filename or 'File'} is not a JPG or PNG photo (max 15 MB)")
        checked.append((filename, data))
    faces_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in checked:
        target = faces_dir / filename
        if target.exists():  # phones reuse file names: keep both photos
            target = faces_dir / f"{int(time.time() * 1000)}_{filename}"
        target.write_bytes(data)


async def finish_user(request: Request, name: str, faces_dir: Path, new_photos: int, note: str = ""):
    """List the person, reload the faces, and tell the user how many photos are usable."""
    if not any(u["name"].lower() == name.lower() for u in get_all_authorized_users()):
        add_authorized_user(name, b"", str(faces_dir))
    usable, wrong = 0, []
    if face_recognizer_instance:
        await run_in_threadpool(face_recognizer_instance.load_known_faces)
        counts = {k.lower(): v for k, v in face_recognizer_instance.usable_photos().items()}
        usable = counts.get(name.lower(), 0)
        wrong = next((v for k, v in face_recognizer_instance.ignored.items() if k.lower() == name.lower()), [])
    request.session["users_message"] = (
        f"{name}: {new_photos} new photo(s) saved. Face found in {usable} photo(s) in total."
        + (f" {note}" if note else "")
        + (f" {len(wrong)} photo(s) in this folder show another registered person ({', '.join(sorted({o for _, o in wrong}))}) and are not used." if wrong else "")
        + ("" if usable >= 5 else " Add more clear photos: 5 to 10 are best."))
    return RedirectResponse(url="/users", status_code=302)


@app.post("/users/add")
async def add_user(request: Request, name: str = Form(...), photos: List[UploadFile] = File(...)):
    require_login(request)
    name, faces_dir = person_folder(name)

    await save_photos(faces_dir, photos)
    return await finish_user(request, name, faces_dir, len(photos))


@app.post("/users/add_photo/{name}")
async def add_photo_to_user(request: Request, name: str, photos: List[UploadFile] = File(...)):
    require_login(request)
    name, faces_dir = person_folder(name)

    await save_photos(faces_dir, photos)
    return await finish_user(request, name, faces_dir, len(photos))


CAPTURE_PHOTOS = 5
_capture_lock = threading.Lock()


@app.post("/users/capture")
async def capture_user(request: Request, name: str = Form(...)):
    """Take several photos in about 4 seconds and keep only those that show this one person."""
    require_login(request)
    name, faces_dir = person_folder(name)
    if camera_instance is None or face_recognizer_instance is None:
        raise HTTPException(status_code=503, detail="Camera not available")

    def _capture():
        import cv2
        problems = []
        saved, seq = 0, camera_instance.wait_new_frame(0, timeout=0)[0]
        for _ in range(CAPTURE_PHOTOS):
            seq, frame = camera_instance.wait_new_frame(seq, timeout=2)
            if frame is None:
                problem = "the camera gave no picture"
            else:
                problem = face_recognizer_instance.check_new_photo(frame, name)
            if problem:
                problems.append(problem)
            else:
                faces_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(faces_dir / f"{name}_{int(time.time() * 1000)}.jpg"), frame)
                saved += 1
            time.sleep(0.6)
        return saved, problems

    if not _capture_lock.acquire(blocking=False):
        request.session["users_message"] = "Photos are already being taken. Please wait, then press Capture once."
        return RedirectResponse(url="/users", status_code=302)
    try:
        saved, problems = await run_in_threadpool(_capture)
    finally:
        _capture_lock.release()
    why = f"{len(problems)} photo(s) not saved: {'; '.join(sorted(set(problems)))}." if problems else ""
    if not saved:
        request.session["users_message"] = f"{why} Only {name} must be in front of the camera, in good light."
        return RedirectResponse(url="/users", status_code=302)
    return await finish_user(request, name, faces_dir, saved, why)


@app.post("/users/delete/{user_id}")
async def remove_user(request: Request, user_id: int):
    """Remove a person. The photos are moved out of data/faces (not deleted), so the
    person is really no longer recognised."""
    require_login(request)
    users = get_all_authorized_users()
    name = next((u["name"] for u in users if u["id"] == user_id), None)
    if name is None:
        return RedirectResponse(url="/users", status_code=302)
    for u in users:
        if u["name"].strip().lower() == name.strip().lower():
            delete_authorized_user(u["id"])
    _, faces_dir = person_folder(name)
    if faces_dir.is_dir():
        removed = faces_dir.parent.parent / "removed_faces"
        removed.mkdir(exist_ok=True)
        faces_dir.rename(removed / f"{faces_dir.name}_{int(time.time())}")
    if face_recognizer_instance:
        await run_in_threadpool(face_recognizer_instance.load_known_faces)
    request.session["users_message"] = f"{name} was removed and is no longer recognised."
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
        "smtp_username": os.getenv("SMTP_USERNAME", ""),
        "smtp_password_set": bool(os.getenv("SMTP_PASSWORD")),
        "email_recipient": os.getenv("EMAIL_RECIPIENT", ""),
        "smtp_server": get_setting("smtp_server", "smtp.gmail.com"),
        "smtp_port": get_setting("smtp_port", "587"),
        "camera_source": mask_url(camera_instance.source) if camera_instance else "auto",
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
                          smtp_port: str = Form("587")):
    require_login(request)
    set_setting("visitor_mode", visitor_mode)
    set_setting("confidence_threshold", confidence)
    set_setting("console_log", console_log)
    set_setting("log_level", log_level)
    apply_log_level(log_level)
    set_setting("smtp_username", smtp_username)
    if smtp_password:  # empty field = keep the old password
        set_setting("smtp_password", smtp_password)
    set_setting("email_recipient", email_recipient)
    set_setting("smtp_server", smtp_server)
    set_setting("smtp_port", smtp_port)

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

    return RedirectResponse(url="/settings", status_code=302)


# --- Test Notifications ---

@app.post("/settings/test_email")
async def test_email(request: Request):
    user = require_login(request)
    from src.notifications.notifier import EmailNotifier
    notifier = EmailNotifier()
    ok = await run_in_threadpool(notifier.send, "OmniGuard Test", "This is a test email from OmniGuard dashboard.")
    log_activity(user, "test_email", "success" if ok else "failed", request.client.host)
    return JSONResponse({"success": ok, "message": "Email sent successfully!" if ok else "Failed — check SMTP credentials."})


# --- Camera Source ---

@app.post("/settings/camera")
async def update_camera(request: Request, camera_source: str = Form(...)):
    user = require_login(request)
    camera_source = camera_source.strip()
    if "@" in camera_source:
        raise HTTPException(status_code=400, detail="Do not type the camera password here. "
                            "Fill the CAMERA_ lines in .env and enter: hikvision")
    source = int(camera_source) if camera_source.isdigit() else camera_source
    if camera_instance:
        await run_in_threadpool(camera_instance.switch_source, source)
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
    per_camera = {}
    for name, dets in list(current_frame_detections.items()):
        mine = per_camera[name] = {"person": 0, "fire": 0, "weapon": 0}
        for det in dets:
            cls = det.get("class")
            if cls in counts:
                counts[cls] += 1
                mine[cls] += 1
    return JSONResponse({**counts, "cameras": per_camera})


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
        "camera": any(c.connected for c in cameras_instance),
        "cameras": [{"name": c.name, "connected": c.connected} for c in cameras_instance],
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
    frame = cv2.resize(frame, ROI_REF_SIZE)  # the ROI editor draws in this size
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

    media_type = "video/mp4" if path.suffix == ".mp4" else "video/x-msvideo"
    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if range_header:
        start, end = range_header.replace("bytes=", "").split("-")
        start = int(start)
        end = min(int(end), file_size - 1) if end else file_size - 1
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
            _stream(), status_code=206, media_type=media_type,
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
        _full_stream(), media_type=media_type,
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
