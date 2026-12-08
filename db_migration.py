"""Versioned SQLite migration; no UI or ASR dependencies."""
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from contextlib import closing

DEFAULT_SESSION = "جلسات من"

def columns(c, name):
    return {row[1] for row in c.execute(f"PRAGMA table_info({name})")}

def create_jobs(c):
    c.execute("""
        CREATE TABLE IF NOT EXISTS jobs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            path TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued',
            progress REAL NOT NULL DEFAULT 0,
            transcript TEXT NOT NULL DEFAULT '',
            words_json TEXT NOT NULL DEFAULT '[]',
            segments_json TEXT NOT NULL DEFAULT '[]',
            error TEXT NOT NULL DEFAULT '',
            model_key TEXT NOT NULL DEFAULT '',
            beam INTEGER NOT NULL DEFAULT 8,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(session_id, path)
        )
    """)

def session_id(c, name, now):
    c.execute("INSERT OR IGNORE INTO sessions(name,created_at) VALUES(?,?)", (name,now))
    return c.execute("SELECT id FROM sessions WHERE name=?", (name,)).fetchone()[0]

def legacy_segments(value):
    # Retain the original segment JSON and copy only real, existing word timestamps.
    try:
        segments = json.loads(value or "[]")
    except (TypeError, ValueError):
        return "[]", "[]"
    if not isinstance(segments, list):
        return "[]", "[]"
    words = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        for word in segment.get("words") or []:
            if isinstance(word, dict):
                words.append(dict(word))
    return json.dumps(segments, ensure_ascii=False), json.dumps(words, ensure_ascii=False)

def initialize_database(path):
    path = Path(path)
    with closing(sqlite3.connect(path, timeout=30)) as c:
        c.row_factory = sqlite3.Row
        old = columns(c, "jobs")
        legacy = bool(old and "session_id" not in old)
        if legacy:
            if not {"id","session","path"}.issubset(old):
                raise RuntimeError("Unrecognized legacy database; no changes were made.")
            # SQLite backup includes committed WAL contents, unlike copying just the database file.
            backup_path = path.with_name(path.name + ".pre-v2-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".bak")
            with closing(sqlite3.connect(backup_path)) as backup:
                c.backup(backup)
        now = datetime.now().isoformat()
        # DDL and inserts are one transaction: a failed migration leaves the original schema intact.
        with c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("""CREATE TABLE IF NOT EXISTS sessions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            )""")
            session_id(c, DEFAULT_SESSION, now)
            if legacy:
                c.execute("ALTER TABLE jobs RENAME TO jobs_legacy_v1")
            create_jobs(c)
            if legacy:
                for row in c.execute("SELECT * FROM jobs_legacy_v1 ORDER BY id").fetchall():
                    data = dict(row)
                    name = str(data.get("session") or DEFAULT_SESSION)
                    sid = session_id(c, name, now)
                    media = str(data.get("path") or "")
                    # Preserve even duplicate legacy records instead of silently dropping them.
                    if c.execute("SELECT 1 FROM jobs WHERE session_id=? AND path=?", (sid,media)).fetchone():
                        sid = session_id(c, f"{name} (legacy #{data['id']})", now)
                    segments, words = legacy_segments(data.get("segments"))
                    updated = data.get("updated") or now
                    c.execute("""INSERT INTO jobs(
                        id,session_id,path,status,progress,transcript,words_json,
                        segments_json,error,model_key,beam,created_at,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                        data["id"], sid, media, data.get("status") or "queued",
                        data.get("progress") or 0, data.get("transcript") or "",
                        words, segments, data.get("error") or "", "", 8, updated, updated
                    ))
                if c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] != c.execute("SELECT COUNT(*) FROM jobs_legacy_v1").fetchone()[0]:
                    raise RuntimeError("Migration row count mismatch; changes rolled back.")
                c.execute("DROP TABLE jobs_legacy_v1")
            c.execute("""UPDATE jobs SET status='paused',
                error='برنامه پیش از پایان پردازش بسته شده بود.'
                WHERE status='processing'""")
            c.execute("PRAGMA user_version=2")
