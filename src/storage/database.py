"""Database module for OmniGuard - SQLite operations."""

import os
import base64
import sqlite3
import uuid
import threading
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "omniguard.db"

# Thread-local connection pool: one persistent connection per thread.
_local = threading.local()


def _close_thread_connection():
    """Close and discard the thread-local connection if open."""
    conn = getattr(_local, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        _local.conn = None


# Keys whose values are encrypted at rest in the settings table.
_SENSITIVE_KEYS = {
    "smtp_password", "twilio_token", "twilio_sid",
    "smtp_username", "twilio_from", "twilio_to",
}


def _get_fernet():
    """Return a Fernet instance keyed from SECRET_KEY, or None if unavailable."""
    secret = os.getenv("SECRET_KEY", "")
    if not secret:
        return None
    try:
        from cryptography.fernet import Fernet
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=b"omniguard_settings_v1",
            iterations=100_000,
        )
        key = base64.urlsafe_b64encode(kdf.derive(secret.encode()))
        return Fernet(key)
    except Exception:
        return None


def _encrypt(value: str) -> str:
    f = _get_fernet()
    if f is None:
        return value
    return f.encrypt(value.encode()).decode()


def _decrypt(value: str) -> str:
    f = _get_fernet()
    if f is None:
        return value
    try:
        return f.decrypt(value.encode()).decode()
    except Exception:
        # Value was stored before encryption was enabled — return as-is
        return value


def get_connection():
    """Return the thread-local SQLite connection, creating it if needed."""
    conn = getattr(_local, "conn", None)
    if conn is not None and getattr(_local, "path", None) != str(DB_PATH):
        _close_thread_connection()  # DB_PATH was changed (tests, restore): reopen
        conn = None
    if conn is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        _local.conn = conn
        _local.path = str(DB_PATH)
    return conn


def init_db():
    """Initialize database tables."""
    conn = get_connection()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS admins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS authorized_users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            face_encoding BLOB,
            image_path TEXT,
            added_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT UNIQUE NOT NULL,
            detection_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            max_confidence REAL NOT NULL,
            severity TEXT NOT NULL DEFAULT 'info',
            threat_type TEXT,
            is_authorized INTEGER DEFAULT 0,
            person_name TEXT,
            in_roi INTEGER DEFAULT 1,
            bbox_x1 INTEGER,
            bbox_y1 INTEGER,
            bbox_x2 INTEGER,
            bbox_y2 INTEGER,
            frame_width INTEGER,
            frame_height INTEGER,
            evidence_path TEXT,
            action_taken TEXT,
            reviewed INTEGER DEFAULT 0,
            first_seen TEXT DEFAULT (datetime('now')),
            last_seen TEXT DEFAULT (datetime('now')),
            timestamp TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            detection_id INTEGER,
            alert_type TEXT NOT NULL,
            severity TEXT NOT NULL DEFAULT 'high',
            message TEXT,
            sent_via TEXT,
            acknowledged INTEGER DEFAULT 0,
            sent_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (detection_id) REFERENCES detections(id)
        );

        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS activity_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            action TEXT NOT NULL,
            detail TEXT,
            ip_address TEXT,
            timestamp TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS recordings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            mode TEXT NOT NULL,
            detection_id INTEGER,
            size_bytes INTEGER DEFAULT 0,
            duration_seconds REAL DEFAULT 0,
            started_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (detection_id) REFERENCES detections(id)
        );
    """)
    # Added for several cameras (21 Dec 2026): older databases get the column here
    if "camera" not in [r[1] for r in conn.execute("PRAGMA table_info(detections)")]:
        conn.execute("ALTER TABLE detections ADD COLUMN camera TEXT")
    conn.commit()


# --- Admin Operations ---

def create_admin(username: str, password_hash: str):
    conn = get_connection()
    conn.execute(
        "INSERT OR IGNORE INTO admins (username, password_hash) VALUES (?, ?)",
        (username, password_hash),
    )
    conn.commit()


def get_admin(username: str):
    conn = get_connection()
    return conn.execute(
        "SELECT * FROM admins WHERE username = ?", (username,)
    ).fetchone()


def get_all_admins():
    conn = get_connection()
    return conn.execute("SELECT id, username, created_at FROM admins ORDER BY id").fetchall()


def delete_admin(admin_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM admins WHERE id = ?", (admin_id,))
    conn.commit()


def update_admin_password(username: str, new_hash: str):
    conn = get_connection()
    conn.execute("UPDATE admins SET password_hash = ? WHERE username = ?", (new_hash, username))
    conn.commit()


# --- Authorized Users Operations ---

def add_authorized_user(name: str, face_encoding: bytes, image_path: str):
    conn = get_connection()
    conn.execute(
        "INSERT INTO authorized_users (name, face_encoding, image_path) VALUES (?, ?, ?)",
        (name, face_encoding, image_path),
    )
    conn.commit()


def get_all_authorized_users():
    conn = get_connection()
    return conn.execute("SELECT * FROM authorized_users").fetchall()


def delete_authorized_user(user_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM authorized_users WHERE id = ?", (user_id,))
    conn.commit()


# --- Detection Operations ---

def log_detection(detection_class: str, confidence: float, severity: str = "info",
                  threat_type: str = None, is_authorized: bool = False,
                  person_name: str = None, in_roi: bool = True,
                  bbox: list = None, frame_size: tuple = None,
                  evidence_path: str = None, action_taken: str = None, camera: str = None):
    conn = get_connection()
    event_id = str(uuid.uuid4())
    bx1, by1, bx2, by2 = bbox if bbox else (None, None, None, None)
    fw, fh = frame_size if frame_size else (None, None)
    cursor = conn.execute(
        """INSERT INTO detections
           (event_id, detection_class, confidence, max_confidence, severity, threat_type,
            is_authorized, person_name, in_roi,
            bbox_x1, bbox_y1, bbox_x2, bbox_y2, frame_width, frame_height,
            evidence_path, action_taken, camera)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (event_id, detection_class, confidence, confidence, severity, threat_type,
         int(is_authorized), person_name, int(in_roi),
         bx1, by1, bx2, by2, fw, fh,
         evidence_path, action_taken, camera),
    )
    detection_id = cursor.lastrowid
    conn.commit()
    return detection_id


def update_detection(detection_id: int, confidence: float, evidence_path: str = None):
    """Update an existing detection event with better confidence/evidence."""
    conn = get_connection()
    if evidence_path:
        conn.execute(
            """UPDATE detections SET max_confidence = MAX(max_confidence, ?),
               last_seen = datetime('now'), evidence_path = ?
               WHERE id = ?""",
            (confidence, evidence_path, detection_id),
        )
    else:
        conn.execute(
            """UPDATE detections SET max_confidence = MAX(max_confidence, ?),
               last_seen = datetime('now') WHERE id = ?""",
            (confidence, detection_id),
        )
    conn.commit()


def get_detections(limit: int = 50, severity: str = None, detection_class: str = None):
    conn = get_connection()
    query = "SELECT * FROM detections"
    params = []
    filters = []
    if severity:
        filters.append("severity = ?")
        params.append(severity)
    if detection_class:
        filters.append("detection_class = ?")
        params.append(detection_class)
    if filters:
        query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)
    return conn.execute(query, params).fetchall()


def get_detection_stats():
    conn = get_connection()
    stats = {}
    stats["total"] = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    stats["critical"] = conn.execute("SELECT COUNT(*) FROM detections WHERE severity='critical'").fetchone()[0]
    stats["high"] = conn.execute("SELECT COUNT(*) FROM detections WHERE severity='high'").fetchone()[0]
    stats["today"] = conn.execute(
        "SELECT COUNT(*) FROM detections WHERE date(timestamp) = date('now')"
    ).fetchone()[0]
    return stats


def get_detections_by_hour():
    """Returns detection counts per hour for the last 24 hours."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT strftime('%H', timestamp) as hour, COUNT(*) as count
        FROM detections
        WHERE timestamp >= datetime('now', '-24 hours')
        GROUP BY hour ORDER BY hour
    """).fetchall()
    data = {str(i).zfill(2): 0 for i in range(24)}
    for row in rows:
        data[row["hour"]] = row["count"]
    return data


# --- Alert Operations ---

def delete_detection(detection_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM alerts WHERE detection_id = ?", (detection_id,))
    conn.execute("DELETE FROM detections WHERE id = ?", (detection_id,))
    conn.commit()


def delete_all_detections():
    conn = get_connection()
    conn.execute("DELETE FROM alerts")
    conn.execute("DELETE FROM detections")
    conn.commit()


def delete_alert(alert_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM alerts WHERE id = ?", (alert_id,))
    conn.commit()


def delete_all_alerts():
    conn = get_connection()
    conn.execute("DELETE FROM alerts")
    conn.commit()


def log_alert(detection_id: int, alert_type: str, severity: str, message: str, sent_via: str):
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO alerts (detection_id, alert_type, severity, message, sent_via) VALUES (?, ?, ?, ?, ?)",
        (detection_id, alert_type, severity, message, sent_via),
    )
    conn.commit()
    return cur.lastrowid


def set_alert_sent_via(alert_id: int, sent_via: str):
    conn = get_connection()
    conn.execute("UPDATE alerts SET sent_via = ? WHERE id = ?", (sent_via, alert_id))
    conn.commit()


def get_alerts(limit: int = 50):
    conn = get_connection()
    return conn.execute(
        "SELECT * FROM alerts ORDER BY sent_at DESC LIMIT ?", (limit,)
    ).fetchall()


# --- Settings Operations ---

def set_setting(key: str, value: str):
    stored = _encrypt(value) if key in _SENSITIVE_KEYS else value
    conn = get_connection()
    conn.execute(
        "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
        (key, stored),
    )
    conn.commit()


def get_setting(key: str, default: str = None):
    conn = get_connection()
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    if row is None:
        return default
    return _decrypt(row["value"]) if key in _SENSITIVE_KEYS else row["value"]


# --- Activity Log ---

def log_activity(username: str, action: str, detail: str = None, ip_address: str = None):
    conn = get_connection()
    conn.execute(
        "INSERT INTO activity_log (username, action, detail, ip_address) VALUES (?, ?, ?, ?)",
        (username, action, detail, ip_address),
    )
    conn.commit()


def get_activity_log(limit: int = 100):
    conn = get_connection()
    return conn.execute(
        "SELECT * FROM activity_log ORDER BY timestamp DESC LIMIT ?", (limit,)
    ).fetchall()


# --- Alert Acknowledgement ---

def acknowledge_alert(alert_id: int):
    conn = get_connection()
    conn.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
    conn.commit()


def get_unacknowledged_count():
    conn = get_connection()
    return conn.execute("SELECT COUNT(*) FROM alerts WHERE acknowledged = 0").fetchone()[0]


# --- Evidence Cleanup ---

def get_evidence_files():
    conn = get_connection()
    return conn.execute(
        "SELECT id, evidence_path, timestamp FROM detections WHERE evidence_path IS NOT NULL ORDER BY timestamp DESC"
    ).fetchall()


def clear_evidence_path(detection_id: int):
    conn = get_connection()
    conn.execute("UPDATE detections SET evidence_path = NULL WHERE id = ?", (detection_id,))
    conn.commit()


# --- Recording Operations ---

def log_recording(filename: str, filepath: str, mode: str,
                  detection_id: int = None, size_bytes: int = 0, duration_seconds: float = 0):
    conn = get_connection()
    conn.execute(
        """INSERT INTO recordings (filename, filepath, mode, detection_id, size_bytes, duration_seconds)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (filename, filepath, mode, detection_id, size_bytes, duration_seconds),
    )
    conn.commit()


def get_recordings(limit: int = 100, mode: str = None):
    conn = get_connection()
    query = "SELECT * FROM recordings"
    params = []
    if mode:
        query += " WHERE mode = ?"
        params.append(mode)
    query += " ORDER BY started_at DESC LIMIT ?"
    params.append(limit)
    return conn.execute(query, params).fetchall()


def delete_recording(recording_id: int):
    conn = get_connection()
    row = conn.execute("SELECT filepath FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    if row:
        Path(row["filepath"]).unlink(missing_ok=True)
    conn.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
    conn.commit()


def get_recording_stats():
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*), SUM(size_bytes) FROM recordings").fetchone()
    return {"count": total[0] or 0, "total_bytes": total[1] or 0}


# --- Backup / Restore ---

def backup_db(dest_path: Path):
    """Hot-copy the live database to dest_path using SQLite backup API."""
    src = get_connection()
    dst = sqlite3.connect(str(dest_path))
    src.backup(dst)
    dst.close()


def restore_db(src_path: Path):
    """Replace the live database with src_path using SQLite backup API."""
    # Close the thread-local connection so the restore can overwrite the live DB.
    _close_thread_connection()
    src = sqlite3.connect(str(src_path))
    dst = sqlite3.connect(str(DB_PATH))
    src.backup(dst)
    dst.close()
    src.close()
