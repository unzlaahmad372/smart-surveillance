"""FastAPI Dashboard for OmniGuard - Web interface."""

import os
from typing import List
from pathlib import Path
from fastapi import FastAPI, Request, Form, Depends, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
import bcrypt

from src.storage.database import (
    init_db, get_admin, create_admin, get_detections, get_alerts,
    get_all_authorized_users, add_authorized_user, delete_authorized_user,
    get_setting, set_setting, get_detection_stats,
)

app = FastAPI(title="OmniGuard Dashboard")
app.add_middleware(SessionMiddleware, secret_key=os.getenv("SECRET_KEY", "omniguard-secret"))

BASE_DIR = Path(__file__).parent
static_dir = BASE_DIR / "static"
if static_dir.exists() and any(static_dir.iterdir()):
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))



# Will be set from main.py
camera_instance = None
detector_instance = None
decision_engine_instance = None
face_recognizer_instance = None


def set_instances(camera, detector, engine, face_recognizer=None):
    global camera_instance, detector_instance, decision_engine_instance, face_recognizer_instance
    camera_instance = camera
    detector_instance = detector
    decision_engine_instance = engine
    face_recognizer_instance = face_recognizer


# --- Auth Helpers ---

def get_current_user(request: Request):
    user = request.session.get("user")
    if not user:
        return None
    return user


def require_login(request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=302, headers={"Location": "/login"})
    return user


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    return templates.TemplateResponse("index.html", {"request": request, "user": user})


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@app.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    admin = get_admin(username)
    if not admin or not bcrypt.checkpw(password.encode(), admin["password_hash"].encode()):
        return templates.TemplateResponse("login.html", {"request": request, "error": "Invalid credentials"})
    request.session["user"] = username
    return RedirectResponse(url="/", status_code=302)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=302)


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

    async def async_frames():
        import asyncio
        while True:
            frame = camera_instance.read_frame()
            if frame is None:
                await asyncio.sleep(0.1)
                continue
            import cv2
            _, buffer = cv2.imencode(".jpg", frame)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
            await asyncio.sleep(0.03)

    return StreamingResponse(
        async_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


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


# --- Alert History ---

@app.get("/alerts", response_class=HTMLResponse)
async def alerts_page(request: Request):
    require_login(request)
    records = get_alerts(limit=100)
    return templates.TemplateResponse("alerts.html", {"request": request, "alerts": records})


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


@app.post("/users/add")
async def add_user(request: Request, name: str = Form(...), photos: List[UploadFile] = File(...)):
    require_login(request)
    name = name.strip()
    project_root = Path(__file__).resolve().parent.parent.parent
    faces_dir = project_root / "data" / "faces" / name
    faces_dir.mkdir(parents=True, exist_ok=True)

    for photo in photos:
        file_path = faces_dir / photo.filename
        with open(file_path, "wb") as f:
            f.write(await photo.read())

    add_authorized_user(name, b"", str(faces_dir))
    if face_recognizer_instance:
        face_recognizer_instance.load_known_faces()
    return RedirectResponse(url="/users", status_code=302)


@app.post("/users/add_photo/{name}")
async def add_photo_to_user(request: Request, name: str, photos: List[UploadFile] = File(...)):
    require_login(request)
    name = name.strip()
    project_root = Path(__file__).resolve().parent.parent.parent
    faces_dir = project_root / "data" / "faces" / name
    faces_dir.mkdir(parents=True, exist_ok=True)

    for photo in photos:
        file_path = faces_dir / photo.filename
        with open(file_path, "wb") as f:
            f.write(await photo.read())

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
    return templates.TemplateResponse("settings.html", {
        "request": request,
        "visitor_mode": visitor_mode,
        "confidence": confidence,
    })


@app.post("/settings/update")
async def update_settings(request: Request,
                          visitor_mode: str = Form("off"),
                          confidence: str = Form("0.5")):
    require_login(request)
    set_setting("visitor_mode", visitor_mode)
    set_setting("confidence_threshold", confidence)

    if decision_engine_instance:
        decision_engine_instance.set_visitor_mode(visitor_mode == "on")
        decision_engine_instance.set_confidence(float(confidence))

    return RedirectResponse(url="/settings", status_code=302)


# --- Setup default admin ---

def setup_default_admin():
    username = os.getenv("ADMIN_USERNAME", "admin")
    password = os.getenv("ADMIN_PASSWORD", "changeme")
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    create_admin(username, hashed)
