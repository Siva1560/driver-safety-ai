"""
database.py - SQLite logger for drowsiness events with Driver Tracking.
Stores every alert event and per-session summaries.
"""

import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join("data", "logs.db")


def _connect() -> sqlite3.Connection:
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    return conn


def init_db():
    """Create tables if they don't exist, and migrate older DBs in place."""
    conn = _connect()
    cur = conn.cursor()
    
    # 1. Create tables with driver_id tracking capability included
    cur.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            driver_id     TEXT DEFAULT 'SYSTEM_DEFAULT',
            timestamp     TEXT    NOT NULL,
            event_type    TEXT    NOT NULL,   -- 'eye_closed' | 'yawn' | 'nod' | 'alert'
            eye_status    TEXT,
            yawn_detected INTEGER,
            eye_frames    INTEGER,
            yawn_frames   INTEGER,
            nod_frames    INTEGER DEFAULT 0
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            driver_id     TEXT DEFAULT 'SYSTEM_DEFAULT',
            start_time    TEXT NOT NULL,
            end_time      TEXT,
            total_alerts  INTEGER DEFAULT 0,
            duration_sec  REAL    DEFAULT 0
        )
    """)
    
    # ── Migration: dynamically patch pre-existing databases ─────────────────
    cur.execute("PRAGMA table_info(events)")
    events_cols = [row[1] for row in cur.fetchall()]
    
    if "nod_frames" not in events_cols:
        cur.execute("ALTER TABLE events ADD COLUMN nod_frames INTEGER DEFAULT 0")
        
    if "driver_id" not in events_cols:
        cur.execute("ALTER TABLE events ADD COLUMN driver_id TEXT DEFAULT 'SYSTEM_DEFAULT'")

    # 👉 ADD THIS CHECK FOR THE MISSING LOCATION COLUMN:
    if "location" not in events_cols:
        cur.execute("ALTER TABLE events ADD COLUMN location TEXT DEFAULT 'Unknown Location'")

    cur.execute("PRAGMA table_info(sessions)")
    sessions_cols = [row[1] for row in cur.fetchall()]
    if "driver_id" not in sessions_cols:
        cur.execute("ALTER TABLE sessions ADD COLUMN driver_id TEXT DEFAULT 'SYSTEM_DEFAULT'")
        
    conn.commit()
    conn.close()

def log_event(driver_id: str, event_type: str, eye_status: str,
              yawn_detected: bool, eye_frames: int, yawn_frames: int,
              nod_frames: int = 0, location: str = "Unknown Location"):
    """Log an explicit biometric event mapped to an active identity."""
    conn = _connect()
    conn.execute("""
        INSERT INTO events
            (driver_id, timestamp, event_type, eye_status, yawn_detected, eye_frames, yawn_frames, nod_frames, location)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (driver_id, datetime.now().isoformat(), event_type,
          eye_status, int(yawn_detected), eye_frames, yawn_frames, nod_frames, location))
    conn.commit()
    conn.close()


def start_session(driver_id: str = "SYSTEM_DEFAULT") -> int:
    """Insert a new session row coupled with the driver ID and return its key id."""
    conn = _connect()
    cur = conn.cursor()
    cur.execute("INSERT INTO sessions (driver_id, start_time) VALUES (?, ?)",
                (driver_id, datetime.now().isoformat(),))
    conn.commit()
    session_id = cur.lastrowid
    conn.close()
    return session_id


def end_session(session_id: int, total_alerts: int, duration_sec: float):
    conn = _connect()
    conn.execute("""
        UPDATE sessions
        SET end_time = ?, total_alerts = ?, duration_sec = ?
        WHERE id = ?
    """, (datetime.now().isoformat(), total_alerts, duration_sec, session_id))
    conn.commit()
    conn.close()


def fetch_recent_events(limit: int = 100) -> list[dict]:
    conn = _connect()
    cur = conn.cursor()
    cur.execute("""
        SELECT timestamp, driver_id, event_type, eye_status, yawn_detected,
               eye_frames, yawn_frames, nod_frames, location
        FROM events
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, row)) for row in cur.fetchall()]
    conn.close()
    return rows

def fetch_sessions() -> list[dict]:
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT id, driver_id, start_time, end_time, total_alerts, duration_sec FROM sessions ORDER BY id DESC")
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, row)) for row in cur.fetchall()]
    conn.close()
    return rows


def fetch_leaderboard_stats() -> list[dict]:
    """Compiles aggregated historical telemetry data per driver for gamification.

    Only counts event types that the current app.py actually produces
    (drowsiness_alert, head_nod_alert). Older/legacy event types still
    sitting in the database from earlier versions of the app (e.g.
    'seatbelt_alert', 'phone_alert', 'phone_use_alert', plain 'alert') are
    excluded so they don't skew safety scores. 'break_reminder' is also
    excluded - it's a wellness nudge, not a safety infraction.
    """
    KNOWN_INFRACTION_TYPES = ("drowsiness_alert", "head_nod_alert")
    conn = _connect()
    cur = conn.cursor()
    placeholders = ",".join("?" for _ in KNOWN_INFRACTION_TYPES)
    cur.execute(f"""
        SELECT driver_id,
               COUNT(*) as total_infractions,
               SUM(CASE WHEN event_type LIKE '%alert%' THEN 1 ELSE 0 END) as total_alerts
        FROM events
        WHERE event_type IN ({placeholders})
        GROUP BY driver_id
    """, KNOWN_INFRACTION_TYPES)
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, row)) for row in cur.fetchall()]
    conn.close()
    return rows