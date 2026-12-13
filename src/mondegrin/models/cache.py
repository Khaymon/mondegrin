"""Persistent, per-recording predictions shared by inference workers."""

import sqlite3
from collections.abc import Callable
from functools import cached_property
from os import environ
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from pydantic import BaseModel, ValidationError

from mondegrin.models.base import Model


class CacheKey(NamedTuple):
    row_hash: str
    model: str
    version: str
    settings_hash: str


class ModelCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._db = sqlite3.connect(
            path, timeout=30, check_same_thread=False, autocommit=True
        )
        try:
            self._db.execute("PRAGMA journal_mode=WAL").fetchone()
            self._db.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    row_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    version TEXT NOT NULL,
                    settings_hash TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    PRIMARY KEY (row_hash, model, version, settings_hash)
                ) WITHOUT ROWID
            """)
        except sqlite3.Error:
            self.close()
            raise

    @classmethod
    def for_dataset(cls, path: Path) -> "ModelCache":
        configured = environ.get("MONDEGRIN_CACHE_PATH")
        return cls(
            Path(configured).expanduser()
            if configured
            else path.parent / ".mondegrin-cache.sqlite3"
        )

    def load(self, key: CacheKey) -> str | None:
        with self._lock:
            row = self._db.execute(
                """
                SELECT prediction FROM predictions
                WHERE row_hash=? AND model=? AND version=? AND settings_hash=?
            """,
                key,
            ).fetchone()
        return row[0] if row else None

    def save(self, key: CacheKey, prediction: str) -> None:
        with self._lock:
            self._db.execute(
                """
                INSERT INTO predictions (row_hash, model, version, settings_hash, prediction)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (row_hash, model, version, settings_hash)
                DO UPDATE SET prediction=excluded.prediction
            """,
                (*key, prediction),
            )

    def close(self) -> None:
        self._db.close()


class CachedModelWrapper[Input, Output: BaseModel]:
    """The pool serializes calls to each wrapper, including first use."""

    def __init__(
        self,
        cache: ModelCache,
        name: str,
        version: str,
        settings_hash: str,
        factory: Callable[[], Model[Input, Output]],
        output_type: type[Output],
    ):
        self.cache = cache
        self.name = name
        self.version = version
        self.settings_hash = settings_hash
        self.factory = factory
        self.output_type = output_type

    @cached_property
    def model(self) -> Model[Input, Output]:
        return self.factory()

    def run(self, row_hash: str, get_input: Callable[[], Input]) -> Output:
        key = CacheKey(row_hash, self.name, self.version, self.settings_hash)
        cached = self.cache.load(key)
        if cached is not None:
            try:
                return self.output_type.model_validate_json(cached)
            except ValidationError:
                pass

        result = self.model.run(get_input())
        self.cache.save(key, result.model_dump_json())
        return result
