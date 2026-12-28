"""
Lightweight SQLite database layer for LungGuard.

Uses only the Python standard library (sqlite3, hashlib, secrets, hmac, json, re)
so no extra dependencies are required.

Stores:
  - users: passwordless accounts (email/phone) + Winkfold avatar preferences
  - otp_codes: SHA-256 hashed 6-digit fallback OTP codes (5-min expiry, 5 tries)
  - sessions: SHA-256 hashed bearer tokens (30-day expiry)
  - scans: saved chest X-ray diagnostic reports per user
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "lungguard.db"

SESSION_TTL_DAYS = 30
OTP_TTL_MINUTES = 5
OTP_MAX_ATTEMPTS = 5

ALLOWED_VARIANTS = {
    "bauhaus",
    "profiles",
    "blocks",
    "petals",
    "planets",
    "doodles",
    "bloom",
    "stamps",
    "pixels",
    "blots",
}
ALLOWED_SHAPES = {"circle", "squircle", "square", "auto"}
ALLOWED_PALETTES = {"editorial", "lungguard", "vivid", "ocean", "pastel", "mono", "sunny"}

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _utcnow().isoformat()


@contextmanager
def get_conn(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path or DB_PATH), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                name TEXT NOT NULL,
                avatar_variant TEXT NOT NULL DEFAULT 'bauhaus',
                avatar_shape TEXT NOT NULL DEFAULT 'circle',
                avatar_palette TEXT NOT NULL DEFAULT 'lungguard',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS otp_codes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL COLLATE NOCASE,
                code_hash TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                used INTEGER NOT NULL DEFAULT 0,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_lg_otp_email
                ON otp_codes (email, used, id DESC);

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_lg_sessions_user ON sessions (user_id);

            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                model TEXT NOT NULL,
                prediction TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                inference_ms REAL,
                image_url TEXT,
                heatmap_url TEXT,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_lg_scans_user_created
                ON scans (user_id, created_at DESC);
            """
        )


def normalize_email(raw: str) -> str:
    email = (raw or "").strip().lower()
    if not email or not _EMAIL_RE.match(email):
        raise ValueError("Please enter a valid email address.")
    return email


def mask_email(email: str) -> str:
    local, domain = email.split("@", 1)
    if len(local) <= 2:
        masked_local = local[0] + "*"
    else:
        masked_local = local[0] + ("*" * min(4, len(local) - 2)) + local[-1]
    return f"{masked_local}@{domain}"


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _hash_otp(email: str, code: str) -> str:
    return hashlib.sha256(f"lungguard-otp:{email}:{code}".encode("utf-8")).hexdigest()


def generate_otp_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


def _user_dict(row: sqlite3.Row, scan_count: Optional[int] = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": row["id"],
        "email": row["email"],
        "name": row["name"],
        "avatar_variant": row["avatar_variant"],
        "avatar_shape": row["avatar_shape"],
        "avatar_palette": row["avatar_palette"],
        "created_at": row["created_at"],
    }
    if scan_count is not None:
        data["saved_scans_count"] = scan_count
    return data


def _scan_summary_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "filename": row["filename"],
        "model": row["model"],
        "prediction": row["prediction"],
        "label": row["label"],
        "confidence": row["confidence"],
        "inference_ms": row["inference_ms"],
        "image_url": row["image_url"],
        "heatmap_url": row["heatmap_url"],
        "created_at": row["created_at"],
    }


# ============================================================
# OTP FALLBACK OPERATIONS
# ============================================================

def create_otp(email: str, code: str, ttl_minutes: int = OTP_TTL_MINUTES, db_path: Optional[Path] = None) -> dict[str, Any]:
    now = _utcnow()
    expires = now + timedelta(minutes=ttl_minutes)
    with get_conn(db_path) as conn:
        conn.execute("UPDATE otp_codes SET used = 1 WHERE email = ? AND used = 0", (email,))
        conn.execute("DELETE FROM otp_codes WHERE expires_at <= ?", (now.isoformat(),))
        conn.execute(
            """
            INSERT INTO otp_codes (email, code_hash, attempts, used, expires_at, created_at)
            VALUES (?, ?, 0, 0, ?, ?)
            """,
            (email, _hash_otp(email, code), expires.isoformat(), now.isoformat()),
        )
    return {"expires_in_sec": ttl_minutes * 60}


def verify_otp(email: str, code: str, max_attempts: int = OTP_MAX_ATTEMPTS, db_path: Optional[Path] = None) -> tuple[bool, str]:
    clean = re.sub(r"\s+", "", code or "")
    if not re.fullmatch(r"\d{6}", clean):
        return False, "Please enter the 6-digit verification code."

    now_iso = _iso_now()
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM otp_codes WHERE email = ? AND used = 0 ORDER BY id DESC LIMIT 1",
            (email,),
        ).fetchone()
        if not row:
            return False, "No active code found. Please request a new OTP."
        if row["expires_at"] <= now_iso:
            conn.execute("UPDATE otp_codes SET used = 1 WHERE id = ?", (row["id"],))
            return False, "This code has expired. Please request a new OTP."
        if row["attempts"] >= max_attempts:
            conn.execute("UPDATE otp_codes SET used = 1 WHERE id = ?", (row["id"],))
            return False, "Too many incorrect attempts. Please request a new OTP."
        if not hmac.compare_digest(_hash_otp(email, clean), row["code_hash"]):
            nxt = int(row["attempts"]) + 1
            used_flag = 1 if nxt >= max_attempts else 0
            conn.execute("UPDATE otp_codes SET attempts = ?, used = ? WHERE id = ?", (nxt, used_flag, row["id"]))
            rem = max(0, max_attempts - nxt)
            return False, (
                "Too many incorrect attempts. Please request a new OTP."
                if rem == 0
                else f"Incorrect code. {rem} attempt{'s' if rem != 1 else ''} left."
            )
        conn.execute("UPDATE otp_codes SET used = 1 WHERE id = ?", (row["id"],))
        return True, "ok"


# ============================================================
# USERS & SESSIONS
# ============================================================

def get_user_by_email(email: str, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
        if not row:
            return None
        cnt = conn.execute("SELECT COUNT(*) FROM scans WHERE user_id = ?", (row["id"],)).fetchone()[0]
    return _user_dict(row, scan_count=int(cnt))


def get_or_create_user(
    email: str,
    name: Optional[str] = None,
    avatar_variant: str = "bauhaus",
    avatar_shape: str = "circle",
    avatar_palette: str = "lungguard",
    db_path: Optional[Path] = None,
) -> tuple[dict[str, Any], bool]:
    clean_email = email.strip().lower()
    existing = get_user_by_email(clean_email, db_path=db_path)
    if existing:
        return existing, False

    default_name = clean_email.split("@", 1)[0]
    clean_name = (name or "").strip()[:80] or default_name
    variant = avatar_variant if avatar_variant in ALLOWED_VARIANTS else "bauhaus"
    shape = avatar_shape if avatar_shape in ALLOWED_SHAPES else "circle"
    palette = avatar_palette if avatar_palette in ALLOWED_PALETTES else "lungguard"

    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO users (email, name, avatar_variant, avatar_shape, avatar_palette, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_email, clean_name, variant, shape, palette, _iso_now()),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _user_dict(row, scan_count=0), True


def create_session(user_id: int, db_path: Optional[Path] = None) -> str:
    token = secrets.token_urlsafe(32)
    now = _utcnow()
    expires = now + timedelta(days=SESSION_TTL_DAYS)
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now.isoformat(),))
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (_hash_token(token), user_id, now.isoformat(), expires.isoformat()),
        )
    return token


def get_user_by_token(token: str, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    if not token:
        return None
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT u.* FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ? AND s.expires_at > ?
            """,
            (_hash_token(token), _iso_now()),
        ).fetchone()
        if not row:
            return None
        cnt = conn.execute("SELECT COUNT(*) FROM scans WHERE user_id = ?", (row["id"],)).fetchone()[0]
    return _user_dict(row, scan_count=int(cnt))


def delete_session(token: str, db_path: Optional[Path] = None) -> None:
    if not token:
        return
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))


def update_user_profile(
    user_id: int,
    name: Optional[str] = None,
    avatar_variant: Optional[str] = None,
    avatar_shape: Optional[str] = None,
    avatar_palette: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    fields: list[str] = []
    values: list[Any] = []
    if name is not None and name.strip():
        fields.append("name = ?")
        values.append(name.strip()[:80])
    if avatar_variant is not None:
        if avatar_variant not in ALLOWED_VARIANTS:
            raise ValueError(f"Invalid avatar variant: {avatar_variant}")
        fields.append("avatar_variant = ?")
        values.append(avatar_variant)
    if avatar_shape is not None:
        if avatar_shape not in ALLOWED_SHAPES:
            raise ValueError(f"Invalid avatar shape: {avatar_shape}")
        fields.append("avatar_shape = ?")
        values.append(avatar_shape)
    if avatar_palette is not None:
        if avatar_palette not in ALLOWED_PALETTES:
            raise ValueError(f"Invalid avatar palette: {avatar_palette}")
        fields.append("avatar_palette = ?")
        values.append(avatar_palette)

    with get_conn(db_path) as conn:
        if fields:
            values.append(user_id)
            conn.execute(f"UPDATE users SET {', '.join(fields)} WHERE id = ?", values)
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return None
        cnt = conn.execute("SELECT COUNT(*) FROM scans WHERE user_id = ?", (user_id,)).fetchone()[0]
    return _user_dict(row, scan_count=int(cnt))


# ============================================================
# SAVED SCANS
# ============================================================

def save_scan(
    user_id: int,
    filename: str,
    result: dict[str, Any],
    image_url: Optional[str] = None,
    heatmap_url: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    # Strip huge inline base64 heatmap from stored JSON when we already saved a file URL
    stored_result = dict(result)
    if heatmap_url and isinstance(stored_result.get("heatmap"), str) and stored_result["heatmap"].startswith("data:"):
        stored_result["heatmap"] = heatmap_url

    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scans (
                user_id, filename, model, prediction, label, confidence,
                inference_ms, image_url, heatmap_url, result_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                filename,
                str(result.get("model") or "ensemble"),
                str(result.get("prediction") or "UNKNOWN"),
                str(result.get("label") or result.get("prediction") or "Unknown"),
                float(result.get("confidence") or 0.0),
                float(result["inference_ms"]) if result.get("inference_ms") is not None else None,
                image_url,
                heatmap_url,
                json.dumps(stored_result, default=str),
                _iso_now(),
            ),
        )
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _scan_summary_dict(row)


def list_scans(user_id: int, limit: int = 50, db_path: Optional[Path] = None) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM scans WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT ?",
            (user_id, max(1, min(limit, 200))),
        ).fetchall()
    return [_scan_summary_dict(r) for r in rows]


def get_scan(user_id: int, scan_id: int, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id)).fetchone()
    if not row:
        return None
    item = _scan_summary_dict(row)
    try:
        item["result"] = json.loads(row["result_json"] or "{}")
    except Exception:
        item["result"] = {}
    return item


def delete_scan(user_id: int, scan_id: int, db_path: Optional[Path] = None) -> bool:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT image_url, heatmap_url FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id)).fetchone()
        if not row:
            return False
        cur = conn.execute("DELETE FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id))
    # Best-effort cleanup of saved upload images
    if cur.rowcount > 0:
        for url in (row["image_url"], row["heatmap_url"]):
            if isinstance(url, str) and url.startswith("/uploads/"):
                fp = BASE_DIR / "uploads" / Path(url).name
                if fp.exists():
                    try:
                        fp.unlink()
                    except Exception:
                        pass
    return cur.rowcount > 0
