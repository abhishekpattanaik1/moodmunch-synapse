"""Local accounts backed by SQLite; credentials never enter agent context."""
import hashlib
import hmac
import secrets
import sqlite3
import time
import uuid
from email.headerregistry import Address

from .db import Database


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 600_000).hex()


def _validate_password(password: str) -> None:
    if not 12 <= len(password) <= 256:
        raise ValueError('Choose a password with 12–256 characters.')


def _account(user_id: str, username: str, salt: str) -> dict:
    return {'id': user_id, 'username': username, 'credential_version': salt}


def _email_address(email: str) -> str:
    value = email.strip()
    try:
        address = Address(addr_spec=value)
    except (ValueError, IndexError) as exc:
        raise ValueError('Enter a valid email address.') from exc
    if not address.username or '.' not in address.domain or len(value) > 254:
        raise ValueError('Enter a valid email address.')
    return address.addr_spec


def create_account(db: Database, username: str, password: str, email: str = '') -> dict:
    username = username.strip().lower()
    if not 3 <= len(username) <= 40 or not all(c.isascii() and (c.isalnum() or c in '._-') for c in username):
        raise ValueError('Choose a username with 3–40 letters, numbers, dots, hyphens or underscores.')
    _validate_password(password)
    email = _email_address(email) if email.strip() else ''
    salt = secrets.token_hex(32)
    password_hash = _hash(password, salt)
    user = _account(uuid.uuid4().hex, username, salt)
    try:
        with db._conn() as c, c:
            c.execute('INSERT INTO users VALUES (?,?,?,?,?)',
                      (user['id'], username, password_hash, salt, time.time()))
            if email:
                c.execute('INSERT INTO account_emails VALUES (?,?)', (user['id'], email))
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
        return _account(row[0], row[1], row[3])
    with db._conn() as c:
        c.execute('''INSERT INTO login_attempts VALUES (?,1,0)
                     ON CONFLICT(username) DO UPDATE SET
                     failures=CASE WHEN locked_until>0 AND locked_until<=? THEN 1 ELSE failures+1 END,
                     locked_until=0''', (username, time.time()))
        c.execute('UPDATE login_attempts SET locked_until=? WHERE username=? AND failures>=5',
                  (time.time() + 900, username))
    return None


def session_is_current(db: Database, account: dict) -> bool:
    with db._conn() as c:
        row = c.execute('SELECT salt FROM users WHERE id=?', (account['id'],)).fetchone()
    return bool(row and hmac.compare_digest(row[0], account.get('credential_version', '')))


def _code_hash(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


def account_email(db: Database, user_id: str) -> str:
    with db._conn() as c:
        row = c.execute('SELECT email FROM account_emails WHERE user_id=?', (user_id,)).fetchone()
    return row[0] if row else ''


def save_account_email(db: Database, account: dict, password: str, email: str) -> None:
    email = _email_address(email)
    verified = authenticate(db, account['username'], password)
    if verified is None:
        raise ValueError('The current password is incorrect.')
    with db._conn() as c, c:
        result = c.execute('''
            INSERT INTO account_emails (user_id, email)
            SELECT id, ? FROM users WHERE id=? AND salt=?
            ON CONFLICT(user_id) DO UPDATE SET email=excluded.email
        ''', (email, account['id'], account.get('credential_version')))
        if result.rowcount != 1:
            raise ValueError('Please sign in again to update your email.')
        c.execute('DELETE FROM email_reset_codes WHERE user_id=?', (account['id'],))


def issue_email_reset_code(db: Database, username: str, email: str) -> tuple[str, str] | None:
    try:
        email = _email_address(email)
    except ValueError:
        return None
    username = username.strip().lower()
    if not 3 <= len(username) <= 40:
        return None
    code = secrets.token_urlsafe(32)
    now = time.time()
    with db._conn() as c:
        result = c.execute('''
            INSERT INTO email_reset_codes (user_id, code_hash, issued_at)
            SELECT u.id, ?, ? FROM users u JOIN account_emails e ON e.user_id=u.id
            WHERE u.username=? AND lower(e.email)=lower(?)
            ON CONFLICT(user_id) DO UPDATE SET code_hash=excluded.code_hash, issued_at=excluded.issued_at
            WHERE email_reset_codes.issued_at <= ?
            RETURNING user_id
        ''', (_code_hash(code), now, username, email, now - 60)).fetchone()
        if result is None:
            return None
        recipient = c.execute('SELECT email FROM account_emails WHERE user_id=?', result).fetchone()[0]
    return recipient, code


def generate_recovery_code(db: Database, account: dict, password: str) -> str:
    verified = authenticate(db, account['username'], password)
    if verified is None:
        raise ValueError('The current password is incorrect.')
    code = secrets.token_urlsafe(32)
    with db._conn() as c:
        result = c.execute('''
            INSERT INTO password_recovery (user_id, code_hash)
            SELECT id, ? FROM users WHERE id=? AND salt=?
            ON CONFLICT(user_id) DO UPDATE SET code_hash=excluded.code_hash
        ''', (_code_hash(code), account['id'], account.get('credential_version')))
        if result.rowcount != 1:
            raise ValueError('Please sign in again to generate a recovery code.')
    return code


def reset_password(db: Database, username: str, code: str, password: str) -> bool:
    _validate_password(password)
    username, code = username.strip().lower(), code.strip()
    if not 3 <= len(username) <= 40 or len(code) != 43:
        return False
    salt = secrets.token_hex(32)
    # The first write locks the database before consuming the code. Both writes
    # commit together, so two concurrent requests cannot reuse the same code.
    with db._conn() as c, c:
        used = c.execute('''
            DELETE FROM password_recovery
            WHERE user_id=(SELECT id FROM users WHERE username=?) AND code_hash=?
            RETURNING user_id
        ''', (username, _code_hash(code))).fetchone()
        if used is None:
            used = c.execute('''
                DELETE FROM email_reset_codes
                WHERE user_id=(SELECT id FROM users WHERE username=?) AND code_hash=? AND issued_at>=?
                RETURNING user_id
            ''', (username, _code_hash(code), time.time() - 900)).fetchone()
            if used is None:
                return False
        password_hash = _hash(password, salt)
        c.execute('UPDATE users SET password_hash=?, salt=? WHERE id=?', (password_hash, salt, used[0]))
        c.execute('DELETE FROM login_attempts WHERE username=?', (username,))
        c.execute('DELETE FROM password_recovery WHERE user_id=?', used)
        c.execute('DELETE FROM email_reset_codes WHERE user_id=?', used)
    return True
