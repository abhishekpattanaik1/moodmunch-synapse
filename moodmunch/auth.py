"""Local accounts backed by SQLite; credentials never enter agent context."""
import hashlib
import hmac
import secrets
import sqlite3
import time
import uuid

from .db import Database


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 600_000).hex()


def create_account(db: Database, username: str, password: str) -> dict:
    username = username.strip().lower()
    if not 3 <= len(username) <= 40 or not all(c.isascii() and (c.isalnum() or c in '._-') for c in username):
        raise ValueError('Choose a username with 3–40 letters, numbers, dots, hyphens or underscores.')
    if not 12 <= len(password) <= 256:
        raise ValueError('Choose a password with 12–256 characters.')
    salt = secrets.token_hex(32)
    password_hash = _hash(password, salt)
    user = {'id': uuid.uuid4().hex, 'username': username}
    try:
        with db._conn() as c:
            c.execute('INSERT INTO users VALUES (?,?,?,?,?)',
                      (user['id'], username, password_hash, salt, time.time()))
    except sqlite3.IntegrityError:
        raise ValueError('That username is unavailable. Please choose another.') from None
    return user


def authenticate(db: Database, username: str, password: str) -> dict | None:
    username = username.strip().lower()[:256]
    with db._conn() as c:
        attempt = c.execute('SELECT failures,locked_until FROM login_attempts WHERE username=?', (username,)).fetchone()
        if attempt and attempt[1] > time.time():
            raise ValueError('Too many attempts. Please try again in 15 minutes.')
        row = c.execute('SELECT id,username,password_hash,salt FROM users WHERE username=?', (username,)).fetchone()
    # Use the same expensive check for unknown accounts to reduce timing leaks.
    digest = _hash(password[:257], row[3] if row else '00' * 32)
    if row and len(password) <= 256 and hmac.compare_digest(digest, row[2]):
        with db._conn() as c:
            c.execute('DELETE FROM login_attempts WHERE username=?', (username,))
        return {'id': row[0], 'username': row[1]}
    with db._conn() as c:
        c.execute('''INSERT INTO login_attempts VALUES (?,1,0)
                     ON CONFLICT(username) DO UPDATE SET
                     failures=CASE WHEN locked_until>0 AND locked_until<=? THEN 1 ELSE failures+1 END,
                     locked_until=0''', (username, time.time()))
        c.execute('UPDATE login_attempts SET locked_until=? WHERE username=? AND failures>=5',
                  (time.time() + 900, username))
    return None
