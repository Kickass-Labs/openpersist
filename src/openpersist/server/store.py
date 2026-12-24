"""The saved session: goal, notes, actions and results, as an append-only log. Screen images are never saved."""

import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class TakenOver(Exception):
    """A newer connection has this session now, perhaps on another server."""


class Store(Protocol):
    """Where sessions are saved. `FileStore` is ours; a hosted service can bring another."""

    async def open(self) -> None: ...

    async def close(self) -> None: ...

    async def create(self, model: str, customer: str = "", app: str = "") -> "SavedSession": ...

    async def find(self, session_id: str, customer: str = "") -> tuple[str, str] | None:
        """The model and app of this customer's session, or None if they have no such session."""

    async def take(self, session_id: str) -> "SavedSession":
        """Opens a saved session again. From here on, any earlier connection can no longer add to it."""

    async def events(self, session_id: str) -> list[tuple[str, dict]]: ...

    async def add(self, saved: "SavedSession", kind: str, data: dict) -> None:
        """Raises TakenOver if a newer connection has the session."""

    async def end(self, saved: "SavedSession") -> None: ...


SCHEMA = """
create table if not exists sessions (
    id text primary key,
    model text not null,
    customer text not null,
    app text not null,
    connections integer not null default 1,
    created_at text not null default current_timestamp,
    ended_at text
);
create table if not exists events (
    session_id text not null references sessions (id) on delete cascade,
    seq integer not null,
    kind text not null,
    data text not null,
    at text not null default current_timestamp,
    primary key (session_id, seq)
);
"""


class FileStore:
    """One file, for a service on someone's own computer.

    Each call is one short transaction, so it runs without a thread of its own.
    """

    def __init__(self, path: str | Path):
        self.path = path

    async def open(self) -> None:
        self._db = sqlite3.connect(self.path, isolation_level=None)  # every statement is its own transaction
        self._db.execute("pragma journal_mode = wal")
        self._db.execute("pragma synchronous = full")  # what is saved also survives a power cut
        self._db.executescript(SCHEMA)

    async def close(self) -> None:
        self._db.close()

    async def create(self, model: str, customer: str = "", app: str = "") -> "SavedSession":
        session_id = str(uuid.uuid4())
        self._db.execute(
            "insert into sessions (id, model, customer, app) values (?, ?, ?, ?)",
            (session_id, model, customer, app),
        )
        return SavedSession(self, session_id, 1)

    async def find(self, session_id: str, customer: str = "") -> tuple[str, str] | None:
        return self._db.execute(
            "select model, app from sessions where id = ? and customer = ?", (session_id, customer)
        ).fetchone()

    async def take(self, session_id: str) -> "SavedSession":
        [(connection,)] = self._db.execute(
            "update sessions set connections = connections + 1, ended_at = null where id = ? returning connections",
            (session_id,),
        ).fetchall()
        return SavedSession(self, session_id, connection)

    async def events(self, session_id: str) -> list[tuple[str, dict]]:
        rows = self._db.execute(
            "select kind, data from events where session_id = ? order by seq", (session_id,)
        )
        return [(kind, json.loads(data)) for kind, data in rows]

    async def add(self, saved: "SavedSession", kind: str, data: dict) -> None:
        added = self._db.execute(
            "insert into events (session_id, seq, kind, data) "
            "select id, (select coalesce(max(seq), 0) + 1 from events where session_id = id), ?, ? "
            "from sessions where id = ? and connections = ?",
            (kind, json.dumps(data), saved.id, saved.connection),
        )
        if not added.rowcount:
            raise TakenOver

    async def end(self, saved: "SavedSession") -> None:
        self._db.execute(
            "update sessions set ended_at = current_timestamp where id = ? and connections = ?",
            (saved.id, saved.connection),
        )


@dataclass
class SavedSession:
    """One connection's hold on a saved session."""

    store: Store
    id: str
    connection: int

    async def add(self, kind: str, data: dict) -> None:
        """What the kinds mean is up to the session that adds them."""
        await self.store.add(self, kind, data)

    async def events(self) -> list[tuple[str, dict]]:
        return await self.store.events(self.id)

    async def end(self) -> None:
        await self.store.end(self)
