"""Persistent, per-recording predictions shared by inference workers."""

import sqlite3
from collections.abc import Callable
from os import environ
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from pydantic import BaseModel, NonNegativeFloat, PositiveInt, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from mondegrin.models.base import Model

CREATE_TABLE = """
    CREATE TABLE IF NOT EXISTS predictions (
        row_hash TEXT NOT NULL,
        model TEXT NOT NULL,
        version TEXT NOT NULL,
        settings_hash TEXT NOT NULL,
        prediction TEXT NOT NULL,
        PRIMARY KEY (row_hash, model, version, settings_hash)
    ) WITHOUT ROWID
"""

SELECT_PREDICTION = """
    SELECT prediction FROM predictions
    WHERE row_hash = ? AND model = ? AND version = ? AND settings_hash = ?
"""

UPSERT_PREDICTION = """
    INSERT INTO predictions (row_hash, model, version, settings_hash, prediction)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT (row_hash, model, version, settings_hash)
    DO UPDATE SET prediction = excluded.prediction
"""


class CacheKey(NamedTuple):
    row_hash: str
    model: str
    version: str
    settings_hash: str


class ModelCacheSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MONDEGRIN_CACHE_", env_ignore_empty=True
    )

    timeout: NonNegativeFloat = 30
    batch_size: PositiveInt = 128


class ModelCache:
    def __init__(self, path: Path, settings: ModelCacheSettings | None = None):
        self.settings = settings or ModelCacheSettings()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._pending: dict[CacheKey, str] = {}
        self._db = sqlite3.connect(
            path,
            timeout=self.settings.timeout,
            check_same_thread=False,
            isolation_level="DEFERRED",
        )
        try:
            self._db.execute("PRAGMA journal_mode=WAL").fetchone()
            self._db.execute(CREATE_TABLE)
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
            if key in self._pending:
                return self._pending[key]
            row = self._db.execute(SELECT_PREDICTION, key).fetchone()
        return row[0] if row else None

    def save(self, key: CacheKey, prediction: str) -> None:
        with self._lock:
            self._pending[key] = prediction
            if len(self._pending) >= self.settings.batch_size:
                self._flush()

    def _flush(self) -> None:
        # Keep the SQLite writer lock confined to the batch, outside inference.
        if not self._pending:
            return
        with self._db:
            self._db.executemany(
                UPSERT_PREDICTION,
                ((*key, value) for key, value in self._pending.items()),
            )
        self._pending.clear()

    def close(self) -> None:
        with self._lock:
            try:
                self._flush()
            finally:
                self._db.close()


class CachedModelWrapper[Input, Output: BaseModel]:
    """Initialize the shared model once, only on a cache miss."""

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

        self._model: Model[Input, Output] | None = None
        self._init_lock = Lock()

    @property
    def model(self) -> Model[Input, Output]:
        with self._init_lock:
            if self._model is None:
                self._model = self.factory()
            return self._model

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
