"""User accounts and login sessions, stored in SQLite.

    python -m backend.accounts create  someone@example.com     # e.g. when sign-up is closed
    python -m backend.accounts set-password someone@example.com # also signs them out everywhere

Passwords are kept only as salted scrypt hashes and session tokens only as SHA-256 hashes, so a
leaked database gives neither away.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from backend.core import get_config

_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.environ.get("VG_DATA_DIR") or _ROOT / "data" / "processed") / "accounts.db"

MIN_PASSWORD, MAX_PASSWORD = 10, 200
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")

# OWASP's recommended scrypt cost at 32 MB. The semaphore stops a burst of logins from using up
# all memory and CPU.
_SCRYPT = {"n": 2**15, "r": 8, "p": 3, "maxmem": 64 * 1024 * 1024}
_hashing = threading.BoundedSemaphore(2)

MAX_FAILURES, FAILURE_WINDOW = 10, 15 * 60
_attempts: dict[str, list[float]] = {}
_attempts_lock = threading.Lock()


class AccountError(ValueError):
    """The message is safe to show to the user."""


class TooManyAttempts(AccountError):
    pass


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at REAL NOT NULL
            );
            """
        )
        with conn:  # commit, or roll back on error
            yield conn
    finally:
        conn.close()


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    with _hashing:
        digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"{salt.hex()}:{digest.hex()}"


def _password_matches(password: str, stored: str) -> bool:
    salt = bytes.fromhex(stored.partition(":")[0])
    return hmac.compare_digest(_hash_password(password, salt), stored)


_NO_USER = f"{'00' * 16}:{'00' * 64}"  # hashed against for unknown emails, so both take as long


def _clean_email(email: str) -> str:
    email = email.strip().lower()
    if len(email) > 254 or not _EMAIL.fullmatch(email):
        raise AccountError("Enter a valid email address.")
    return email


def _check_password_rules(password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise AccountError(f"Use a password with at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AccountError(f"Use a password with at most {MAX_PASSWORD} characters.")


def create_user(email: str, password: str) -> int:
    email = _clean_email(email)
    _check_password_rules(password)
    hashed = _hash_password(password)
    try:
        with _connect() as conn:
            return conn.execute(
                "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                (email, hashed, time.time()),
            ).lastrowid
    except sqlite3.IntegrityError:
        raise AccountError("An account with this email already exists.") from None


def set_password(email: str, password: str) -> None:
    email = _clean_email(email)
    _check_password_rules(password)
    hashed = _hash_password(password)
    with _connect() as conn:
        row = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if row is None:
            raise AccountError("No account with this email.")
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hashed, row[0]))
        conn.execute("DELETE FROM sessions WHERE user_id = ?", row)


def _record_attempt(email: str) -> None:
    now = time.monotonic()
    with _attempts_lock:
        if len(_attempts) > 10_000:  # made-up emails must not grow this without limit
            for key in [k for k, t in _attempts.items() if now - t[-1] > FAILURE_WINDOW]:
                del _attempts[key]
        recent = [t for t in _attempts.get(email, []) if now - t < FAILURE_WINDOW]
        if len(recent) >= MAX_FAILURES:
            raise TooManyAttempts("Too many attempts. Wait 15 minutes and try again.")
        _attempts[email] = [*recent, now]  # counted before hashing, so parallel guesses count too


def check_login(email: str, password: str) -> int:
    """Returns the user id. Raises AccountError without saying which part was wrong."""
    email = email.strip().lower()[:254]
    _record_attempt(email)
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()
    user_id, stored = row or (None, _NO_USER)
    if not _password_matches(password[: MAX_PASSWORD + 1], stored) or user_id is None:
        raise AccountError("Wrong email or password.")
    with _attempts_lock:
        _attempts.pop(email, None)
    return user_id


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id: int) -> str:
    token, now = secrets.token_urlsafe(32), time.time()
    with _connect() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
        conn.execute(
            "INSERT INTO sessions VALUES (?, ?, ?)",
            (_token_hash(token), user_id, now + get_config().auth.session_days * 86400),
        )
    return token


def end_session(token: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


def user_for_token(token: str) -> tuple[int, str] | None:
    """(user id, email), or None if the token is unknown or expired."""
    with _connect() as conn:
        return conn.execute(
            "SELECT users.id, users.email FROM sessions JOIN users ON users.id = sessions.user_id "
            "WHERE token_hash = ? AND expires_at > ?",
            (_token_hash(token), time.time()),
        ).fetchone()


def main() -> int:
    import argparse
    from getpass import getpass

    ap = argparse.ArgumentParser(description="Manage VoiceGuard accounts.")
    ap.add_argument("action", choices=["create", "set-password"])
    ap.add_argument("email")
    args = ap.parse_args()
    password = getpass("Password: ")
    if getpass("Again: ") != password:
        print("The passwords don't match.")
        return 1
    try:
        (create_user if args.action == "create" else set_password)(args.email, password)
    except AccountError as exc:
        print(exc)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
