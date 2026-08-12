"""Database module for OmniGuard - SQLite operations."""

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "omniguard.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database tables."""
    conn = get_connection()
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
    """)
    conn.commit()
    conn.close()


# --- Admin Operations ---

def create_admin(username: str, password_hash: str):
    conn = get_connection()
    conn.execute(
        "INSERT OR IGNORE INTO admins (username, password_hash) VALUES (?, ?)",
        (username, password_hash),
    )
    conn.commit()
    conn.close()


def get_admin(username: str):
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM admins WHERE username = ?", (username,)
    ).fetchone()
    conn.close()
    return row


# --- Authorized Users Operations ---

def add_authorized_user(name: str, face_encoding: bytes, image_path: str):
    conn = get_connection()
    conn.execute(
        "INSERT INTO authorized_users (name, face_encoding, image_path) VALUES (?, ?, ?)",
        (name, face_encoding, image_path),
    )
    conn.commit()
    conn.close()


def get_all_authorized_users():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM authorized_users").fetchall()
    conn.close()
    return rows


def delete_authorized_user(user_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM authorized_users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()


# --- Detection Operations ---

def log_detection(detection_class: str, confidence: float, severity: str = "info",
                  threat_type: str = None, is_authorized: bool = False,
                  person_name: str = None, in_roi: bool = True,
                  bbox: list = None, frame_size: tuple = None,
                  evidence_path: str = None, action_taken: str = None):
    conn = get_connection()
    event_id = str(uuid.uuid4())
    bx1, by1, bx2, by2 = bbox if bbox else (None, None, None, None)
    fw, fh = frame_size if frame_size else (None, None)
    cursor = conn.execute(
        """INSERT INTO detections
           (event_id, detection_class, confidence, max_confidence, severity, threat_type,
            is_authorized, person_name, in_roi,
            bbox_x1, bbox_y1, bbox_x2, bbox_y2, frame_width, frame_height,
            evidence_path, action_taken)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (event_id, detection_class, confidence, confidence, severity, threat_type,
         int(is_authorized), person_name, int(in_roi),
         bx1, by1, bx2, by2, fw, fh,
         evidence_path, action_taken),
    )
    detection_id = cursor.lastrowid
    conn.commit()
    conn.close()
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
    conn.close()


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
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return rows


def get_detection_stats():
    conn = get_connection()
    stats = {}
    stats["total"] = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    stats["critical"] = conn.execute("SELECT COUNT(*) FROM detections WHERE severity='critical'").fetchone()[0]
    stats["high"] = conn.execute("SELECT COUNT(*) FROM detections WHERE severity='high'").fetchone()[0]
    stats["today"] = conn.execute(
        "SELECT COUNT(*) FROM detections WHERE date(timestamp) = date('now')"
    ).fetchone()[0]
    conn.close()
    return stats


# --- Alert Operations ---

def log_alert(detection_id: int, alert_type: str, severity: str, message: str, sent_via: str):
    conn = get_connection()
    conn.execute(
        "INSERT INTO alerts (detection_id, alert_type, severity, message, sent_via) VALUES (?, ?, ?, ?, ?)",
        (detection_id, alert_type, severity, message, sent_via),
    )
    conn.commit()
    conn.close()


def get_alerts(limit: int = 50):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM alerts ORDER BY sent_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return rows


# --- Settings Operations ---

def set_setting(key: str, value: str):
    conn = get_connection()
    conn.execute(
        "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
        (key, value),
    )
    conn.commit()
    conn.close()


def get_setting(key: str, default: str = None):
    conn = get_connection()
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row["value"] if row else default
