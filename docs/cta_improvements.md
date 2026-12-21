# OmniGuard — CTA Improvement Plan

**Author:** Chief Technical Architect
**Date:** 2025
**Scope:** Architectural improvements identified after full codebase review

---

## Overview

This document records all architectural and engineering improvements identified during the CTA assessment of OmniGuard. Each item includes current behaviour, the identified problem, the proposed solution, affected files, and acceptance criteria.

Improvements are classified as:
- P0: Critical — security, reliability or correctness issues that must be fixed
- P1: High value — architectural improvements with measurable benefit
- P2: Performance, maintainability and operational improvements
- P3: Optional future enhancements

---

## P0 — Critical

### P0-1: CSRF Protection Missing on All POST Endpoints

**Current implementation:**
All POST endpoints in `src/dashboard/app.py` rely solely on session cookie authentication. There are no CSRF tokens on any form or API endpoint.

**Identified limitation:**
Any authenticated admin who visits a malicious web page while logged in could have requests forged against the dashboard. This includes `/api/shutdown`, `/detections/clear`, `/users/delete/{id}`, and `/admin/restore`.

**Proposed solution:**
Add `starlette-csrf` middleware to `app.py`. This adds a CSRF token to all state-changing POST requests automatically. Alternatively implement the double-submit cookie pattern manually.

**Technical justification:**
CSRF is a well-understood attack class. The dashboard has destructive endpoints (shutdown, clear all detections, restore DB) that are high-value targets.

**Expected benefits:**
POST requests from foreign origins are rejected with 403.

**Potential risks:**
Any non-browser API client (e.g. scripts calling POST endpoints directly) will need to include the CSRF token.

**Implementation complexity:** Low

**Affected files:**
- `src/dashboard/app.py`
- `requirements.txt` (add `starlette-csrf` or implement manually)

**Acceptance criteria:**
- A POST to `/api/shutdown` from a different origin (no CSRF token) returns 403
- All existing dashboard form submissions continue to work

**Documentation to update:**
- `docs/audit_report.md` Section 7
- `docs/omniguard_report.md` security section

---

### P0-2: Default Password Not Rejected at Startup

**Current implementation:**
`.env.example` ships with `ADMIN_PASSWORD=changeme`. There is no check at startup that rejects weak or default passwords.

**Identified limitation:**
A user who copies `.env.example` to `.env` without changing the password will deploy a system with a trivially guessable admin password. The system starts and runs normally with no warning.

**Proposed solution:**
In `setup_default_admin()` in `src/dashboard/app.py`, add a check before creating the admin account:
- Reject password `changeme` explicitly
- Reject passwords shorter than 8 characters
- Log a clear error and raise `RuntimeError` to prevent startup

**Technical justification:**
Default credentials are one of the most common causes of compromised systems. A startup-time hard stop is the only reliable mitigation.

**Expected benefits:**
Systems with default credentials cannot start. The operator is forced to set a real password before the system runs.

**Potential risks:**
Existing deployments with weak passwords will fail to start after this change if the admin account does not yet exist. Existing accounts are not affected (check only runs on first-time creation).

**Implementation complexity:** Trivial

**Affected files:**
- `src/dashboard/app.py` — `setup_default_admin()`
- `.env.example` — add comment warning

**Acceptance criteria:**
- `python main.py` with `ADMIN_PASSWORD=changeme` exits with a clear error message
- `python main.py` with a strong password starts normally
- Existing admin accounts are not affected

**Documentation to update:**
- `docs/omniguard_report.md` deployment section
- `README.md` setup instructions

---

### P0-3: Post-Processing Worker Has No Exception Handler

**Current implementation:**
In `main.py`, the `post_processing_worker` function dispatches to `_process_det` with no surrounding try/except block.

**Identified limitation:**
Any unhandled exception inside `_process_det` (e.g. a database write failure, an unexpected detection format, a DeepFace crash) will propagate up and silently kill the post-processing thread. The system continues running — the camera streams, the dashboard responds — but all detections are silently dropped. No alerts are sent. No DB entries are written. There is no restart mechanism for this thread.

**Proposed solution:**
Wrap the `_process_det` call inside `post_processing_worker` in a broad try/except. Log the exception with full traceback. Continue the loop. This mirrors the watchdog pattern already used for the surveillance thread.

**Technical justification:**
The post-processing thread is the most critical thread in the system. It is the only path from detection to alert. Silent failure here means the system appears healthy while providing no security.

**Expected benefits:**
A single exception in detection processing does not stop all future detections. The failure is logged and the worker continues.

**Potential risks:**
None. Catching exceptions in a worker loop is standard practice.

**Implementation complexity:** Trivial

**Affected files:**
- `main.py` — `post_processing_worker` inner function

**Acceptance criteria:**
- Injecting a `RuntimeError` into `_process_det` does not kill the worker thread
- The exception is logged with traceback
- The next detection is processed normally

**Documentation to update:**
- `docs/audit_report.md` Section 4 (code fixes)

---

## P1 — High Value

### P1-1: Temporal Confirmation to Reduce False Positives

**Current implementation:**
In `main.py` surveillance loop, a single frame with confidence >= 0.5 is sufficient to trigger the full alert pipeline (DB write, evidence save, email, SMS).

**Identified limitation:**
The fire model has mAP@0.5 = 0.452 and the weapon model has mAP@0.5 = 0.268. These are low-accuracy models. A single-frame trigger means reflections, camera artefacts, brief occlusions, and lighting changes will generate false alerts. This erodes trust in the system.

**Proposed solution:**
Add a sliding window confirmation mechanism to `EventTracker`. Before escalating a detection to alert level, require the class to appear in at least N of the last M frames. Suggested defaults:
- fire: 2 detections in last 5 frames
- weapon: 2 detections in last 5 frames
- person: 1 detection in last 3 frames (already fast-moving)

Make N and M configurable per class in `settings.yaml` under `decision_engine.confirmation`.

**Technical justification:**
Temporal consistency is the standard approach to reducing single-frame false positives in video surveillance. It adds latency of at most M * frame_interval (e.g. 5 * 3 * 33ms = ~500ms) which is acceptable for a home security system.

**Expected benefits:**
- Significant reduction in false positive alerts for fire and weapon
- No change to true positive rate for sustained detections
- Configurable per threat class

**Potential risks:**
- Adds ~500ms latency to alert triggering for fire/weapon
- A very brief genuine threat (e.g. weapon shown for 1 frame) may not trigger

**Implementation complexity:** Medium

**Affected files:**
- `src/decision_engine/event_tracker.py` — add frame history per class
- `src/decision_engine/engine.py` — pass confirmation result to evaluate()
- `config/settings.yaml` — add confirmation config block
- `tests/test_core.py` — add confirmation tests

**Acceptance criteria:**
- A single fire detection frame does not trigger an alert
- Two fire detections within 5 frames triggers an alert
- Existing tests pass
- Confirmation thresholds are configurable in settings.yaml

**Documentation to update:**
- `docs/omniguard_report.md` Section 4 (decision engine)
- `docs/audit_report.md` Section 6 (AI/ML audit)

---

### P1-2: Eliminate Temp File Writes in Face Recognition

**Current implementation:**
`src/face_recognition/recognizer.py` writes the cropped face region to a temp JPEG file on disk (`data/temp_face_{tid}.jpg`) before passing it to `DeepFace.verify()`.

**Identified limitation:**
Every person detection causes a disk write. On a busy system this is a continuous I/O hit. Temp files can also accumulate if cleanup fails mid-exception (the `finally` block attempts cleanup but a crash before it runs leaves orphans).

**Proposed solution:**
DeepFace.verify() accepts a numpy ndarray directly as `img1_path`. Pass the cropped face array directly instead of writing to disk. Remove all temp file creation, cleanup, and the `_get_temp_path()` helper.

**Technical justification:**
Eliminating unnecessary disk I/O is a straightforward improvement. The DeepFace API supports in-memory images. The existing temp file approach was a workaround that is no longer needed.

**Expected benefits:**
- No disk writes during face recognition
- No temp file accumulation risk
- Slightly faster face recognition (no encode/decode cycle)

**Potential risks:**
DeepFace ndarray support should be verified against the pinned version (`deepface==0.0.92`) before removing the file path. If ndarray is not supported in that version, the fix requires a version bump.

**Implementation complexity:** Low

**Affected files:**
- `src/face_recognition/recognizer.py`
- `main.py` — remove orphan temp file cleanup on startup (lines 14-15)

**Acceptance criteria:**
- No files created in `data/` during face recognition
- Face recognition returns correct results
- Existing tests pass

**Documentation to update:**
- `docs/audit_report.md` Section 4

---

### P1-3: Database Indexes on Hot Query Columns

**Current implementation:**
`init_db()` in `src/storage/database.py` creates the `detections` table with no indexes beyond the primary key.

**Identified limitation:**
The following queries run on every dashboard page load and API call with no index support:
- `get_detections(severity=...)` — filters on `severity`
- `get_detections_by_hour()` — filters on `timestamp`
- `get_detection_stats()` — aggregates on `severity`
- `get_detections(detection_class=...)` — filters on `detection_class`

As the detections table grows (the system already has 200+ evidence files suggesting hundreds of detections), these become full table scans.

**Proposed solution:**
Add the following indexes in `init_db()`:

```sql
CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections(timestamp);
CREATE INDEX IF NOT EXISTS idx_detections_severity ON detections(severity);
CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(detection_class);
CREATE INDEX IF NOT EXISTS idx_alerts_detection_id ON alerts(detection_id);
CREATE INDEX IF NOT EXISTS idx_activity_timestamp ON activity_log(timestamp);
```

**Technical justification:**
SQLite uses full table scans when no index exists. For a table with thousands of rows, indexed queries are orders of magnitude faster. Index creation is idempotent (`IF NOT EXISTS`) and safe to add to an existing database.

**Expected benefits:**
- Dashboard page loads faster as detection history grows
- Detection stats API responds faster
- No schema migration required — indexes can be added to existing databases

**Potential risks:**
Indexes add a small write overhead and increase database file size slightly. For this workload (read-heavy, infrequent writes) the trade-off is strongly positive.

**Implementation complexity:** Trivial

**Affected files:**
- `src/storage/database.py` — `init_db()`

**Acceptance criteria:**
- `EXPLAIN QUERY PLAN SELECT * FROM detections WHERE severity = 'critical'` shows index usage
- Existing tests pass

**Documentation to update:**
- `docs/omniguard_report.md` Section 4.4 (database schema)

---

### P1-4: Evidence Retention Policy

**Current implementation:**
The recorder prunes old video recordings via `_prune_old_recordings()`. Evidence images in the `evidence/` directory have no equivalent cleanup mechanism.

**Identified limitation:**
The `evidence/` directory already contains 250+ JPEG files. On a continuously running system this will grow indefinitely. There is no configuration for evidence retention and no automatic cleanup.

**Proposed solution:**
Add an `_prune_old_evidence()` function to `main.py` or the recorder that:
- Reads acknowledged detections older than `retention_days` from the DB
- Deletes the associated evidence file from disk
- Calls `clear_evidence_path()` to null the DB reference

Run this on the same schedule as the backup scheduler (every 6 hours) or as part of the recorder's existing 5-second maintenance loop.

Add `evidence_retention_days` to `config/settings.yaml` (default: 30, same as recordings).

**Technical justification:**
Evidence images are typically 50-200KB each. At the observed rate of ~10 detections/hour during active use, 30 days of retention would accumulate ~7,200 files and ~1GB of storage. Without pruning this grows without bound.

**Expected benefits:**
- Bounded evidence storage
- Consistent retention policy across recordings and evidence
- Configurable via settings

**Potential risks:**
Evidence files that have not been reviewed/acknowledged should not be deleted. The pruning logic must check `reviewed` or `acknowledged` status before deleting.

**Implementation complexity:** Low

**Affected files:**
- `main.py` or `src/recording/recorder.py`
- `src/storage/database.py` — add `get_old_evidence()` query
- `config/settings.yaml`

**Acceptance criteria:**
- Evidence files older than retention threshold are deleted on schedule
- Unacknowledged/unreviewed evidence is not deleted
- `evidence/` directory size is bounded after running for retention_days

**Documentation to update:**
- `docs/omniguard_report.md` Section 4.5 (storage)
- `README.md`

---

### P1-5: Extract Surveillance Pipeline from main.py

**Current implementation:**
`surveillance_loop()`, `_process_det()`, and `save_evidence()` are defined as functions and closures inside `main.py`. The `main.py` file is 350+ lines.

**Identified limitation:**
- `_process_det` is a closure inside `surveillance_loop` which is inside `main()` — it cannot be unit tested without starting the full application
- Business logic (evidence saving, alert dispatch, DB logging) is mixed with application wiring
- Any change to detection processing requires editing `main.py`

**Proposed solution:**
Create `src/pipeline/surveillance.py` containing a `SurveillancePipeline` class:
- `__init__` accepts all dependencies (camera, detector, face_recognizer, engine, notifier, recorder, db)
- `start(stop_event)` starts the loop threads
- `stop()` signals shutdown
- `process_detection(frame, det, face_result)` is a public method containing the current `_process_det` logic — fully testable

`main.py` becomes a thin wiring layer: load config, instantiate components, create pipeline, start uvicorn.

**Technical justification:**
Separation of concerns. The surveillance pipeline is the core business logic of the system. It should be independently testable and maintainable without touching application startup code.

**Expected benefits:**
- `_process_det` logic becomes unit testable
- `main.py` reduces from 350 to ~100 lines
- Pipeline can be instantiated in tests without starting uvicorn

**Potential risks:**
This is a refactor with no logic changes. Risk is regression — all existing tests must pass after the move.

**Implementation complexity:** Medium

**Affected files:**
- `main.py` — simplified
- New file: `src/pipeline/__init__.py`
- New file: `src/pipeline/surveillance.py`
- `tests/test_core.py` — update imports if needed

**Acceptance criteria:**
- All existing tests pass
- `main.py` is under 120 lines
- `SurveillancePipeline.process_detection()` can be called in a unit test without a camera

**Documentation to update:**
- `docs/omniguard_report.md` Section 5 (implementation)
- `README.md` project structure

---

### P1-6: Separate Session Key from Encryption Key

**Current implementation:**
`SECRET_KEY` from `.env` is used for two independent purposes:
1. Starlette `SessionMiddleware` secret (session signing)
2. PBKDF2 key derivation for Fernet credential encryption in `src/storage/database.py`

**Identified limitation:**
If `SECRET_KEY` is rotated (e.g. after a suspected compromise), all encrypted credentials in the database become unreadable. Conversely, the session signing key and the encryption key have different security properties and rotation schedules — they should not be the same value.

**Proposed solution:**
Derive two separate keys from `SECRET_KEY` using different salts:
- Session key: `SECRET_KEY` as-is (no change)
- Fernet key: PBKDF2 derived from `SECRET_KEY` with salt `b"omniguard_fernet_v2"` (different from current `b"omniguard_settings_v1"`)

This is backward compatible — existing encrypted values used the old salt and will fail to decrypt, triggering the existing graceful fallback (returns plaintext). The user re-enters credentials once after upgrade.

Alternatively, add an optional `ENCRYPTION_KEY` env var — if set, use it for Fernet; if not, fall back to `SECRET_KEY` derivation.

**Technical justification:**
Key separation is a standard cryptographic principle. Session tokens and encrypted data at rest have different threat models and should use independent keys.

**Expected benefits:**
- Rotating the session key does not invalidate encrypted credentials
- Clear separation of key purposes

**Potential risks:**
Existing encrypted credentials will need to be re-entered after the salt change. This must be documented clearly in the upgrade notes.

**Implementation complexity:** Low

**Affected files:**
- `src/storage/database.py` — `_get_fernet()`
- `.env.example` — document `ENCRYPTION_KEY` option

**Acceptance criteria:**
- Changing `SECRET_KEY` does not cause decryption failures for credentials stored with `ENCRYPTION_KEY`
- Existing tests pass
- Graceful fallback for pre-encryption plaintext values still works

**Documentation to update:**
- `docs/omniguard_report.md` security section
- `docs/audit_report.md` Section 7

---

## P2 — Performance and Maintainability

### P2-1: Fix O(N) Recording Lookup in Dashboard

**Current implementation:**
`/recordings/thumbnail/{id}` and `/recordings/play/{id}` in `app.py` call `get_recordings(limit=10000)` and then filter in Python with `next(r for r in recs if r["id"] == recording_id)`.

**Identified limitation:**
Full table scan on every thumbnail and video playback request. As the recordings table grows this becomes increasingly slow.

**Proposed solution:**
Add `get_recording_by_id(recording_id: int)` to `src/storage/database.py` using `WHERE id = ?`. Replace the two dashboard endpoints to use this function.

**Implementation complexity:** Trivial

**Affected files:**
- `src/storage/database.py`
- `src/dashboard/app.py`

**Acceptance criteria:**
- Thumbnail and playback endpoints use a single-row lookup
- `EXPLAIN QUERY PLAN` shows primary key lookup

---

### P2-2: GPU Acceleration Detection and Opt-In

**Current implementation:**
YOLO inference always runs on CPU. `torch.cuda.is_available()` is never checked.

**Identified limitation:**
On machines with a compatible GPU, inference runs 5-20x slower than necessary. The system is deployed on a laptop — if it has an NVIDIA GPU, this is a significant missed optimisation.

**Proposed solution:**
Add `device` parameter to `Detector.__init__`. Default to `"cuda"` if `torch.cuda.is_available()`, else `"cpu"`. Make it configurable in `settings.yaml` under `detection.device`. Pass `device=self.device` to YOLO model calls.

**Implementation complexity:** Low

**Affected files:**
- `src/detection/detector.py`
- `config/settings.yaml`

**Acceptance criteria:**
- On a CUDA-capable machine, models load on GPU
- On CPU-only machine, falls back gracefully
- `settings.yaml` `device: cpu` forces CPU mode

---

### P2-3: Log Rotation

**Current implementation:**
`main.py` configures `logging.FileHandler("logs/omniguard.log")` with no size limit or rotation.

**Identified limitation:**
`logs/omniguard.log` grows indefinitely. On a continuously running system this will eventually fill the disk.

**Proposed solution:**
Replace `FileHandler` with `RotatingFileHandler(maxBytes=10*1024*1024, backupCount=5)`. This keeps the last 5 x 10MB = 50MB of logs and automatically rotates.

**Implementation complexity:** Trivial

**Affected files:**
- `main.py` — logging configuration block

**Acceptance criteria:**
- Log file does not exceed 10MB before rotating
- Up to 5 backup files are kept
- Log content is preserved across rotations

---

### P2-4: Arm Scheduler Missed-Event Robustness

**Current implementation:**
`arm_scheduler.py` uses exact string match `current_hhmm == arm_time` with a 30-second poll interval.

**Identified limitation:**
If the poll fires at 22:01 instead of 22:00 (e.g. system under load, sleep drift), the arm event is missed for the entire day. The `last_action` guard prevents it from firing at 22:01 even if the check runs then.

**Proposed solution:**
Change the trigger condition to: fire if the current time is within one poll interval of the target time AND `last_action` has not already fired for this target. Use `datetime` arithmetic instead of string comparison.

**Implementation complexity:** Low

**Affected files:**
- `src/decision_engine/arm_scheduler.py`

**Acceptance criteria:**
- Arm event fires even if the poll runs 29 seconds late
- Arm event does not fire twice in the same minute
- Existing behaviour for on-time polls is unchanged

---

### P2-5: Notification Timeout and Async Dispatch

**Current implementation:**
`NotificationManager.notify()` calls `EmailNotifier().send()` then `SMSNotifier().send()` sequentially in the post-processing thread.

**Identified limitation:**
SMTP connections can take 10-30 seconds to timeout on network failure. This blocks the post-processing thread for that duration, causing the post-processing queue to back up and frames to be dropped.

**Proposed solution:**
Dispatch notifications in a separate daemon thread using `threading.Thread(target=..., daemon=True).start()`. The post-processing thread fires and forgets. Add a 10-second socket timeout to `EmailNotifier.send()` via `smtplib.SMTP(..., timeout=10)`.

**Implementation complexity:** Low

**Affected files:**
- `src/notifications/notifier.py` — add timeout parameter
- `main.py` — dispatch notify in background thread

**Acceptance criteria:**
- Post-processing thread is not blocked by slow SMTP
- SMTP connection times out after 10 seconds
- Notification result is still logged

---

### P2-6: Configurable Inference Image Size

**Current implementation:**
`imgsz=320` is hardcoded for person detection and `imgsz=640` for fire/weapon in `src/detection/detector.py`.

**Identified limitation:**
Cannot tune the accuracy/speed trade-off without modifying source code. Person detection at 320px misses small or distant people.

**Proposed solution:**
Add `person_imgsz`, `fire_imgsz`, `weapon_imgsz` to `settings.yaml` under `detection`. Pass these to `Detector.__init__` and use them in each `_detect_*` method.

**Implementation complexity:** Low

**Affected files:**
- `src/detection/detector.py`
- `config/settings.yaml`
- `main.py` — pass imgsz values from config

**Acceptance criteria:**
- Changing `person_imgsz: 640` in settings.yaml uses 640px for person inference
- Default values match current hardcoded values (320 person, 640 fire/weapon)

---

### P2-7: Health Endpoint Returns Degraded Status

**Current implementation:**
`/api/health` in `app.py` always returns HTTP 200 regardless of system state.

**Identified limitation:**
Monitoring tools and uptime checkers cannot distinguish a healthy system from one with a disconnected camera or dead surveillance thread.

**Proposed solution:**
Return HTTP 503 when:
- `camera_instance.connected` is False
- The surveillance thread reference in `_thread_ref[0]` is not alive

Pass the thread reference to the dashboard via `set_instances()` or expose a health check callback.

**Implementation complexity:** Low

**Affected files:**
- `src/dashboard/app.py`
- `main.py` — pass thread health check to dashboard

**Acceptance criteria:**
- `/api/health` returns 503 when camera is disconnected
- `/api/health` returns 200 when all systems are healthy
- Response body still contains the full health JSON

---

## P3 — Optional Future Enhancements

### P3-1: Object Tracking (SORT/ByteTrack)

Assign persistent IDs to tracked objects across frames. Enables trajectory analysis, reduces duplicate detections for moving objects, and improves the temporal confirmation mechanism (P1-1) by tracking the same object instance rather than relying on class-level counts.

**Suggested library:** `supervision` (Roboflow) — integrates directly with ultralytics YOLO output.

**Affected files:** `src/detection/detector.py`, `src/decision_engine/event_tracker.py`

---

### P3-2: Multi-Camera Support

Current architecture is single-camera. A `CameraManager` that runs one `surveillance_loop` per camera source would enable multi-zone coverage without architectural changes to the detection or decision engine.

**Affected files:** New `src/camera/camera_manager.py`, `main.py`, `config/settings.yaml`

---

### P3-3: Real-Time Dashboard Alerts via Server-Sent Events

Current dashboard polls `/api/current-detections` on a timer. Replace with Server-Sent Events (SSE) for push-based real-time alert delivery. FastAPI supports SSE natively via `StreamingResponse`.

**Affected files:** `src/dashboard/app.py`, `src/dashboard/templates/index.html`, `src/dashboard/templates/live.html`

---

### P3-4: Structured JSON Logging

Replace plain text log lines with structured JSON using `python-json-logger`. Enables log aggregation, filtering by field, and integration with log analysis tools.

**Affected files:** `main.py` — logging configuration

---

### P3-5: CI/CD Pipeline

Add a GitHub Actions workflow that runs `pytest tests/` on every push and pull request. Fail the build on any test regression. Add `pytest-cov` for coverage reporting.

**New files:** `.github/workflows/test.yml`

---

## Implementation Order

Recommended sequence based on risk and effort:

| Order | ID | Description | Effort |
|---|---|---|---|
| 1 | P0-3 | Post-processing worker exception handler | Trivial |
| 2 | P0-2 | Default password startup check | Trivial |
| 3 | P2-3 | Log rotation | Trivial |
| 4 | P1-3 | Database indexes | Trivial |
| 5 | P2-1 | Fix O(N) recording lookup | Trivial |
| 6 | P0-1 | CSRF protection | Low |
| 7 | P1-2 | Eliminate temp file writes in face recognition | Low |
| 8 | P1-4 | Evidence retention policy | Low |
| 9 | P1-6 | Separate session key from encryption key | Low |
| 10 | P2-4 | Arm scheduler robustness | Low |
| 11 | P2-5 | Notification timeout and async dispatch | Low |
| 12 | P2-6 | Configurable inference image size | Low |
| 13 | P2-2 | GPU acceleration | Low |
| 14 | P2-7 | Health endpoint degraded status | Low |
| 15 | P1-1 | Temporal confirmation (false positive reduction) | Medium |
| 16 | P1-5 | Extract surveillance pipeline from main.py | Medium |

---

## Change Log

| Date | Change |
|---|---|
| 2025 | Initial document created from CTA assessment |
