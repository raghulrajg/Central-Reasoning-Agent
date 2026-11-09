"""
Persistent knowledge base.

Everything the agent learns (robot reliability, task durations, Q-values for
recovery and conveyor decisions) lives here, in one SQLite file, so learning
survives restarts and can be pre-trained in the simulator and copied to the
production host.

Two tables:
  state(namespace, data)          learner state as JSON, one row per learner
  experience(t, kind, data)       append-only log of outcomes, for audit and
                                  offline re-training
"""

from __future__ import annotations

import json
import sqlite3
import threading
from typing import Any, Dict, Iterable, Optional


class KnowledgeBase:
    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS state (namespace TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS experience ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL, kind TEXT, data TEXT)"
        )
        self._db.commit()

    def load(self, namespace: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._db.execute(
                "SELECT data FROM state WHERE namespace = ?", (namespace,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, namespace: str, data: Dict[str, Any]):
        with self._lock:
            self._db.execute(
                "INSERT INTO state(namespace, data) VALUES(?, ?) "
                "ON CONFLICT(namespace) DO UPDATE SET data = excluded.data",
                (namespace, json.dumps(data)),
            )
            self._db.commit()

    def record(self, t: float, kind: str, data: Dict[str, Any]):
        with self._lock:
            self._db.execute(
                "INSERT INTO experience(t, kind, data) VALUES(?, ?, ?)",
                (t, kind, json.dumps(data)),
            )
            # commit lazily; save() and close() commit

    def experiences(self, kind: Optional[str] = None) -> Iterable[Dict[str, Any]]:
        with self._lock:
            if kind:
                rows = self._db.execute(
                    "SELECT t, kind, data FROM experience WHERE kind = ? ORDER BY id", (kind,)
                ).fetchall()
            else:
                rows = self._db.execute("SELECT t, kind, data FROM experience ORDER BY id").fetchall()
        for t, k, d in rows:
            yield {"t": t, "kind": k, **json.loads(d)}

    def close(self):
        with self._lock:
            self._db.commit()
            self._db.close()
