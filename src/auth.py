"""
Basic authentication for FinGuard AI.

* Users are stored in a small SQLite database file (data/finguard.db).
  SQLite ships with Python, so there is nothing extra to install.
* Passwords are NEVER stored as plain text. We store a random salt + a PBKDF2-HMAC-SHA256
  hash (200,000 iterations), and compare hashes in constant time.
* On the very first run a demo account is created:   admin / admin123
  (change or delete it for real use).
"""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from datetime import datetime

DB_PATH = os.path.join("data", "finguard.db")
ITERATIONS = 200_000
DEFAULT_USER = ("admin", "admin123")


def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS).hex()


def init_db() -> None:
    """Create the users table (and the demo admin account) if they do not exist."""
    with _connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT UNIQUE NOT NULL,
                salt          TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at    TEXT NOT NULL
            )""")
        count = con.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if count == 0:
        create_user(*DEFAULT_USER)


def create_user(username: str, password: str):
    """Returns (ok, message)."""
    username = username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_]{3,30}", username):
        return False, "Username must be 3-30 characters: letters, numbers or underscore."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    salt = secrets.token_bytes(16)
    try:
        with _connect() as con:
            con.execute(
                "INSERT INTO users (username, salt, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username.lower(), salt.hex(), _hash(password, salt), datetime.now().isoformat(timespec="seconds")))
    except sqlite3.IntegrityError:
        return False, "That username is already taken."
    return True, "Account created. You can log in now."


def verify_user(username: str, password: str) -> bool:
    with _connect() as con:
        row = con.execute("SELECT salt, password_hash FROM users WHERE username = ?",
                          (username.strip().lower(),)).fetchone()
    if row is None:
        _hash(password, b"\x00" * 16)          # same work as a real check (hides whether the user exists)
        return False
    salt, stored = bytes.fromhex(row[0]), row[1]
    return hmac.compare_digest(_hash(password, salt), stored)
