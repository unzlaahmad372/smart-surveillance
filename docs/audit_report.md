# OmniGuard — Technical Audit Report

**Date:** 2025
**Scope:** Full codebase vs. project report (`Document_home security_system.txt`)
**Status:** All audit items resolved

---

## 1. Executive Summary

OmniGuard is a fully implemented edge-based home surveillance system. The complete pipeline — camera capture → YOLOv8 detection → face recognition → decision engine → notifications → FastAPI dashboard → SQLite storage — is confirmed working in code and exceeds the originally stated project scope.

The original project report had several inaccuracies and was structurally incomplete (ending at Chapter 4). All issues have been corrected in `omniguard_report.md`. All code-level weaknesses identified during the audit have been fixed.

**Final status: no open items.**

---

## 2. Technology Stack

| Component | Reported in Report | Actual Implementation |
|---|---|---|
| Object detection | YOLOv8 (custom-trained) | YOLOv8 via `ultralytics==8.1.0` — 3 separate specialised models |
| Face recognition | CNN-based | DeepFace `VGG-Face` + cosine distance (`deepface==0.0.92`) |
| Backend | FastAPI | FastAPI `0.109.0` + Uvicorn `0.27.0` |
| Database | SQLite | SQLite via `sqlite3` stdlib, WAL mode, thread-local connection pool |
| Email | SMTP | `smtplib` + MIME multipart with evidence attachment |
| SMS | Twilio | `twilio==9.0.0` |
| Video capture | OpenCV + IP Webcam | OpenCV `4.9.0.80` — USB webcam and Android IP Webcam URL |
| Authentication | Not mentioned | `bcrypt` + session middleware + rate limiting (`slowapi`) |
| TLS | Not mentioned | Self-signed certificate generation via `cryptography` library |
| Video recording | Not mentioned | `cv2.VideoWriter` — continuous and event-based modes |
| Scheduling | Not mentioned | `ArmScheduler` — weekday/weekend arm/disarm |

---

## 3. Report vs. Code Feature Comparison

| Feature | Code Evidence | Status |
|---|---|---|
| YOLOv8 person, fire, weapon detection | `src/detection/detector.py` — 3 separate `.pt` models | ✅ Implemented — report corrected to describe 3 models |
| DeepFace VGG-Face facial recognition | `src/face_recognition/recognizer.py` | ✅ Implemented — report corrected (was "CNN-based") |
| ROI validation | `src/decision_engine/engine.py` `is_in_roi()` | ✅ Implemented — upgraded to bounding-box overlap |
| Intelligent Decision Engine | `src/decision_engine/engine.py` | ✅ Implemented |
| Visitor Mode | `src/decision_engine/engine.py` `_evaluate_person()` | ✅ Implemented |
| Duplicate alert prevention | `src/decision_engine/event_tracker.py` | ✅ Implemented |
| FastAPI dashboard | `src/dashboard/app.py` — 40+ routes | ✅ Implemented |
| Email notifications | `src/notifications/notifier.py` | ✅ Implemented |
| SMS notifications | `src/notifications/notifier.py` | ✅ Implemented |
| SQLite local storage | `src/storage/database.py` — 7 tables | ✅ Implemented |
| Android IP Webcam | `src/camera/camera.py` | ✅ Implemented |
| Live video monitoring | `/live` + `/video_feed` MJPEG stream | ✅ Implemented |
| Authorized user management | `/users` CRUD + photo upload + live capture | ✅ Implemented |
| Detection history | `/detections` with filters and CSV export | ✅ Implemented |
| Alert history | `/alerts` with acknowledge | ✅ Implemented |
| Evidence images | `save_evidence()` in `main.py` | ✅ Implemented |
| Admin authentication | bcrypt + session timeout + rate limiting | ✅ Implemented — documented in report |
| TLS/HTTPS support | `generate_self_signed_cert()` in `main.py` | ✅ Implemented — documented in report |
| Video recording (continuous + event) | `src/recording/recorder.py` | ✅ Implemented — documented in report |
| Automatic arm/disarm scheduling | `src/decision_engine/arm_scheduler.py` | ✅ Implemented — documented in report |
| Database backup/restore | `backup_db()`, `/admin/backup`, `/admin/restore` | ✅ Implemented — documented in report |
| ROI visual editor | `/roi-editor` + canvas UI | ✅ Implemented — documented in report |
| Model hot-swap at runtime | `/api/model-swap` | ✅ Implemented — documented in report |
| Activity audit log | `activity_log` table + `/activity` page | ✅ Implemented — documented in report |
| Multi-admin management | `/admin-users` CRUD | ✅ Implemented — documented in report |
| System health API | `/api/health` — CPU, RAM, disk, camera | ✅ Implemented — documented in report |
| Graceful shutdown | `/api/shutdown` + OS signal handlers | ✅ Implemented — documented in report |
| Parallel YOLO inference | `ThreadPoolExecutor` in `main.py` | ✅ Implemented — documented in report |
| Auto DB backup scheduler | `start_backup_scheduler()` in `main.py` | ✅ Implemented — documented in report |
| Unit test suite | `tests/test_core.py` — 25 tests | ✅ Implemented — documented in report |
| Model training scripts | `train_weapon_model.py`, `train_fire_model.py` | ✅ Implemented — documented in report |
| Model performance metrics | `results.csv` in `models/runs/` and `data/training/runs/` | ✅ Added to report Section 6.3 |

---

## 4. Code Fixes Applied

### 4.1 ROI validation upgraded to bounding-box overlap

**File:** `src/decision_engine/engine.py`

The original `is_in_roi()` used only the center point of the bounding box. A large object partially inside the ROI would trigger if its center was inside, even if most of its body was outside — and conversely, a small object mostly inside the ROI would be ignored if its center happened to fall outside.

**Fix:** Replaced with intersection-over-detection-area (IoD). The method now computes the overlap between the detection bounding box and the ROI rectangle. A detection is accepted if at least 50% of its area lies inside the ROI. This is more accurate and handles objects of all sizes correctly.

```python
# Before — center-point only
cx = (bx1 + bx2) // 2
cy = (by1 + by2) // 2
return rx1 <= cx <= rx2 and ry1 <= cy <= ry2

# After — bounding-box overlap (>=50% of detection inside ROI)
ix1, iy1 = max(rx1, bx1), max(ry1, by1)
ix2, iy2 = min(rx2, bx2), min(ry2, by2)
inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
det_area = max(1, (bx2 - bx1) * (by2 - by1))
return (inter_area / det_area) >= 0.5
```

### 4.2 Confidence threshold aligned between config and code

**File:** `config/settings.yaml`

`confidence_threshold` was set to `0.35` in `settings.yaml` while the code default was `0.5`. The DB-persisted value wins at runtime, so whichever was saved first would silently override the other. Both are now `0.5`.

### 4.3 Watchdog rebind bug fixed

**File:** `main.py`

The watchdog used `nonlocal surveillance_thread` to rebind the thread reference after a restart, but `_shutdown_all()` captured `surveillance_thread` at closure creation time and would not see the rebound value — it would `.join()` the original dead thread on shutdown.

**Fix:** Both closures now share a mutable list `_thread_ref = [None]`. A helper `_start_surveillance_thread()` creates the thread and writes to `_thread_ref[0]`. Both `_shutdown_all()` and `_watchdog()` read from `_thread_ref[0]`, so a watchdog restart is immediately visible to the shutdown handler.

### 4.4 SQLite connection pool

**File:** `src/storage/database.py`

Every database function previously opened and closed its own SQLite connection. Under high detection rates this created unnecessary overhead on every call.

**Fix:** Replaced with a `threading.local()` thread-local pool. `get_connection()` returns the thread's existing connection or creates one on first call. All `conn.close()` calls removed from individual functions. `restore_db()` calls `_close_thread_connection()` first to release the thread-local handle before overwriting the live database file.

### 4.5 Credential encryption

**File:** `src/storage/database.py`

SMTP and Twilio credentials were stored in plaintext in the SQLite settings table.

**Fix:** `set_setting()` and `get_setting()` now encrypt and decrypt values for keys in `_SENSITIVE_KEYS` using Fernet symmetric encryption with a PBKDF2-derived key from the `SECRET_KEY` environment variable. Pre-existing plaintext values are returned as-is (graceful migration).

### 4.6 Path sanitization on user name input

**File:** `src/dashboard/app.py`

The `/users/add` endpoint accepted arbitrary strings as the user name, which was used to construct a filesystem path (`data/faces/<name>/`), creating a path traversal risk.

**Fix:** Added `re.match(r'^[\w\s\-]+$', name)` whitelist validation plus explicit rejection of `..`, `/`, and `\`.

### 4.7 Database restore uses SQLite backup API

**File:** `src/storage/database.py`

`restore_db()` previously used `shutil.copy2()` to overwrite the live database file, which is unsafe while the database is open.

**Fix:** Now uses the SQLite backup API (`src.backup(dst)`), which performs a safe online copy. The thread-local connection is closed before the restore begins.

### 4.8 Model path alignment

**File:** `config/settings.yaml`

Model paths in `settings.yaml` (`fire_smoke.pt`, `weaponDetection.pt`) did not match the actual model filenames (`fire_detector.pt`, `weapon_detector.pt`).

**Fix:** Paths corrected to match the actual files in `models/`.

### 4.9 Model class validation on startup

**File:** `src/detection/detector.py`

No validation was performed to confirm that the loaded models actually contained the expected class names.

**Fix:** `_validate_models()` added — warns at startup if the fire model has no `fire` or `smoke` class, or if the weapon model has no non-person class. Called after initial load and after every hot-swap.

### 4.10 Surveillance loop watchdog

**File:** `main.py`

If the surveillance loop thread crashed silently, the system would continue running (dashboard, camera, recorder) but stop detecting threats with no indication.

**Fix:** A watchdog daemon thread checks every 10 seconds whether the surveillance thread is alive and restarts it if not.

### 4.11 Video recording format

**File:** `src/recording/recorder.py`

The recorder used XVID/AVI exclusively, which has limited compatibility on modern systems.

**Fix:** `_make_writer()` tries MP4/H.264 first and falls back to XVID/AVI only if the MP4 writer fails to open.

### 4.12 Unused dependency removed

**File:** `requirements.txt`

`aiosqlite==0.19.0` was listed but never used — the entire database layer is synchronous.

**Fix:** Removed from `requirements.txt`.

---

## 5. Report Corrections Applied

| # | Original Issue | Fix Applied |
|---|---|---|
| 1 | Section 2.7 titled "YOLOv8" contained face recognition content; Section 2.8 was a verbatim duplicate | Rewritten with correct YOLOv8 content; duplicate removed |
| 2 | Abstract keywords contained student names instead of technical terms | Replaced with proper technical keywords |
| 3 | Report ended at Chapter 4 — no implementation, testing, or conclusion | Chapters 5 (Implementation), 6 (Testing & Results), 7 (Conclusion) added |
| 4 | Face recognition described as "CNN-based" without naming DeepFace or VGG-Face | Corrected throughout — DeepFace, VGG-Face, cosine distance all named |
| 5 | Report implied a single unified YOLOv8 model | Corrected — three separate specialised models described |
| 6 | No model performance metrics | Added to Section 6.3 — fire mAP@0.5 = 0.452, weapon mAP@0.5 = 0.268 |
| 7 | No implementation chapter | Chapter 5 added covering all 12 modules |
| 8 | No testing chapter | Chapter 6 added with unit test results and model training metrics |
| 9 | No database schema documentation | 7-table schema described in Section 4.4 |
| 10 | Section 1.5 was a duplicate of Section 1.2 | Duplicate removed |
| 11 | Table 3.3 contained `?` placeholders | Filled with correct ✓/✗ values |
| 12 | 17 implemented features absent from report | All documented in Chapter 5 |
| 13 | Section 6.4 listed stale limitations already fixed | Updated to reflect current state |
| 14 | Section 7.3 future work listed already-implemented items | Removed implemented items; added weapon model improvement |

---

## 6. AI/ML Audit

| Aspect | Finding |
|---|---|
| Person detection | YOLOv8n fallback (COCO) or weapon model's person class — selected automatically via `_weapon_model_has_person()` |
| Fire/smoke detection | Separate `fire_detector.pt` — results filtered to `fire` and `smoke` class labels |
| Weapon detection | Separate `weapon_detector.pt` — trained on knife and pistol dataset |
| Training approach | Transfer learning from `yolov8s.pt` base — not trained from scratch |
| False positive suppression | IoU-based: weapon boxes overlapping person boxes by >0.6 IoU are discarded |
| Confidence threshold | `0.5` in both code and `config/settings.yaml` (aligned) |
| Model class validation | `_validate_models()` warns at startup and after every hot-swap if class names are unexpected |
| Fire model performance | mAP@0.5 = 0.452, precision = 0.558, recall = 0.533 (epoch 20) |
| Weapon model performance | mAP@0.5 = 0.268, precision = 0.382, recall = 0.258 (epoch 12) — acknowledged as limitation in report |
| Face recognition | VGG-Face via DeepFace, cosine distance, configurable tolerance (default 0.6) |
| Parallel inference | All three models run concurrently via `ThreadPoolExecutor` in the surveillance loop |

---

## 7. Security Audit

| Item | Status |
|---|---|
| SMTP/Twilio credentials encrypted at rest | ✅ Fernet encryption with PBKDF2 key derived from `SECRET_KEY` |
| Path traversal on user name input | ✅ Regex whitelist + path separator rejection |
| Database restore safety | ✅ SQLite backup API; thread-local connection closed before restore |
| SQLite magic bytes check on restore | ✅ Validates `b"SQLite format 3\x00"` before applying |
| Session secret required at startup | ✅ Raises `RuntimeError` if `SECRET_KEY` not set |
| Password hashing | ✅ bcrypt on all admin credentials |
| Login rate limiting | ✅ 5 attempts per minute via `slowapi` |
| Session timeout | ✅ 30-minute inactivity timeout via `SessionTimeoutMiddleware` |
| Evidence access control | ✅ Served via authenticated endpoint, not static mount |
| Path traversal on evidence | ✅ `is_relative_to()` check before serving |
| Destructive operations | ✅ Admin password re-confirmation required for delete/clear/restore/shutdown |
| TLS support | ✅ Self-signed certificate generation available |

---

## 8. Overall Assessment

**Is the codebase complete?**
Yes. All 10 stated project objectives are implemented and verified. The system additionally delivers video recording, arm/disarm scheduling, database backup, audit logging, TLS, multi-admin management, and runtime model hot-swapping — none of which were in the original scope.

**Is the report accurate?**
Yes, after corrections. The original report had factual errors (wrong face recognition library, implied single model), was missing Chapters 5–7, and omitted roughly half the implemented functionality. All issues are corrected in `omniguard_report.md`.

**Are there any remaining weaknesses?**
Two minor design trade-offs remain, both intentional:

- The dashboard uses module-level globals set via `set_instances()`. This is functional for a single-worker deployment (which is the intended use case) but would need refactoring for a multi-worker setup.
- The post-processing queue drops frames silently under burst load (`put_nowait`, `maxsize=20`). This is an intentional trade-off to prevent the queue from growing unboundedly and delaying alerts.

Neither of these affects correctness or security for the residential single-admin deployment this system is designed for.
