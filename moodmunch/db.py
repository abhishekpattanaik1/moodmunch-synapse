"""SQLite persistence: saved profile, favorites, feedback, orders and agent traces.

One short-lived connection per call keeps this safe under Streamlit's threading.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL, salt TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS login_attempts (
    username TEXT PRIMARY KEY, failures INTEGER NOT NULL, locked_until REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS password_recovery (
    user_id TEXT PRIMARY KEY REFERENCES users(id), code_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS account_emails (
    user_id TEXT PRIMARY KEY REFERENCES users(id), email TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS email_reset_codes (
    user_id TEXT PRIMARY KEY REFERENCES users(id), code_hash TEXT NOT NULL, issued_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS prefs (
    user_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
    PRIMARY KEY (user_id, key)
);
CREATE TABLE IF NOT EXISTS favorites (
    user_id TEXT NOT NULL, dish_id TEXT NOT NULL, ts REAL NOT NULL,
    PRIMARY KEY (user_id, dish_id)
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, dish_id TEXT NOT NULL,
    rating INTEGER NOT NULL, comment TEXT, ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, dish_id TEXT NOT NULL, dish_name TEXT,
    price INTEGER, address TEXT, payment TEXT, status TEXT, ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, turn INTEGER, agent TEXT,
    summary TEXT, data TEXT, ts REAL NOT NULL
);
"""


class Database:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn: Optional[sqlite3.Connection] = None
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        if self.path == ":memory:":  # a single shared connection, otherwise data vanishes
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn = self._memory_conn
            try:
                yield conn
                conn.commit()
            finally:
                pass
            return
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---- profile ---------------------------------------------------------------
    def load_profile(self, user_id: str) -> Dict[str, Any]:
        with self._conn() as c:
            rows = c.execute("SELECT key, value FROM prefs WHERE user_id=?", (user_id,)).fetchall()
        return {k: json.loads(v) for k, v in rows}

    def save_pref(self, user_id: str, key: str, value: Any) -> None:
        with self._conn() as c:
            if value is None or value == []:
                c.execute("DELETE FROM prefs WHERE user_id=? AND key=?", (user_id, key))
            else:
                c.execute(
                    "INSERT OR REPLACE INTO prefs (user_id, key, value) VALUES (?,?,?)",
                    (user_id, key, json.dumps(value)),
                )

    # ---- favorites -------------------------------------------------------------
    def add_favorite(self, user_id: str, dish_id: str) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO favorites (user_id, dish_id, ts) VALUES (?,?,?)",
                (user_id, dish_id, time.time()),
            )

    def remove_favorite(self, user_id: str, dish_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM favorites WHERE user_id=? AND dish_id=?", (user_id, dish_id))

    def list_favorites(self, user_id: str) -> List[str]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT dish_id FROM favorites WHERE user_id=? ORDER BY ts DESC", (user_id,)
            ).fetchall()
        return [r[0] for r in rows]

    # ---- feedback --------------------------------------------------------------
    def add_feedback(self, user_id: str, dish_id: str, rating: int, comment: Optional[str]) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO feedback (user_id, dish_id, rating, comment, ts) VALUES (?,?,?,?,?)",
                (user_id, dish_id, rating, comment, time.time()),
            )

    def latest_ratings(self, user_id: str) -> Dict[str, int]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT dish_id, rating FROM feedback WHERE user_id=? ORDER BY id ASC", (user_id,)
            ).fetchall()
        return {d: r for d, r in rows}  # later rows overwrite earlier ones

    def list_feedback(self, user_id: str) -> List[Dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT dish_id, rating, comment, ts FROM feedback WHERE user_id=? ORDER BY ts DESC", (user_id,)
            ).fetchall()
        return [{"dish_id": r[0], "rating": r[1], "comment": r[2], "ts": r[3]} for r in rows]

    # ---- orders ----------------------------------------------------------------
    def place_orders(self, user_id, dishes, address, payment) -> List[Dict[str, Any]]:
        """Persist a confirmed basket atomically; never leave a partial order."""
        day = datetime.now().strftime("%Y%m%d")
        orders = []
        with self._conn() as c:
            try:
                for dish in dishes:
                    n = c.execute("SELECT COUNT(*) FROM orders WHERE order_id LIKE ?", (f"MM{day}-%",)).fetchone()[0]
                    order_id = f"MM{day}-{n + 1:03d}"
                    status = "Confirmed (Simulated)"
                    c.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?)",
                              (order_id, user_id, dish.id, dish.name, dish.price, address, payment, status, time.time()))
                    orders.append({"order_id": order_id, "dish_id": dish.id, "dish_name": dish.name,
                                   "price": dish.price, "address": address, "payment": payment, "status": status})
            except Exception:
                c.rollback()
                raise
        return orders

    def list_orders(self, user_id: str) -> List[Dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT order_id, dish_name, price, status, ts FROM orders WHERE user_id=?"
                " ORDER BY ts DESC", (user_id,),
            ).fetchall()
        return [
            {"order_id": r[0], "dish_name": r[1], "price": r[2], "status": r[3],
             "date": datetime.fromtimestamp(r[4]).strftime("%d %b %Y %H:%M")}
            for r in rows
        ]

    def count_orders(self, user_id: str) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM orders WHERE user_id=?", (user_id,)).fetchone()[0]

    # ---- traces ----------------------------------------------------------------
    def add_traces(self, session_id: str, turn: int, events: List[Dict[str, Any]]) -> None:
        if not events:
            return
        with self._conn() as c:
            c.executemany(
                "INSERT INTO traces (session_id, turn, agent, summary, data, ts) VALUES (?,?,?,?,?,?)",
                [(session_id, turn, e.get("agent"), e.get("summary"),
                  json.dumps(e.get("data"), default=str), time.time()) for e in events],
            )
