"""Bounded file queue for concurrent audio inference."""

from collections.abc import Collection
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from pydantic import NonNegativeInt, PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

from mondegrin.audio import AudioFormat, prepare_audio
from mondegrin.models.base import AudioModel


class PoolSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MONDEGRIN_POOL_")

    queue_size: NonNegativeInt = 2
    num_workers: PositiveInt = 2


class InferenceError(ValueError):
    def __init__(self, line: int, path: Path, cause: Exception):
        self.line = line
        super().__init__(f"{cause} (audio {path})")


@dataclass
class Pending:
    line: int
    future: Future[dict[str, object]]


class InferencePool(ExitStack):
    def __init__(
        self, models: Collection[AudioModel], settings: PoolSettings | None = None
    ):
        super().__init__()
        self.settings = settings or PoolSettings()
        self.models = tuple(models)
        self.formats = {model.input_format for model in models}
        self._model_locks = {id(model): Lock() for model in self.models}
        self.workers = ThreadPoolExecutor(max_workers=self.settings.num_workers)
        self.callback(self.workers.shutdown, wait=True, cancel_futures=True)
        self.pending: dict[Path, Pending] = {}
        self.results: dict[Path, dict[str, object]] = {}
        self.failure: InferenceError | None = None
        self._failure_lock = Lock()

    def _run(
        self, prepared: dict[AudioFormat, np.ndarray], line: int, path: Path
    ) -> dict[str, object]:
        fields = {}
        for model in self.models:
            result = self._run_model(model, prepared[model.input_format], line, path)
            if result is None:
                return {}
            fields.update(result)
        return fields

    def _run_model(
        self, model: AudioModel, samples: np.ndarray, line: int, path: Path
    ) -> dict[str, object] | None:
        """Return None when an earlier row has already failed."""
        with self._model_locks[id(model)]:
            with self._failure_lock:
                if self.failure is not None and line > self.failure.line:
                    return None
            try:
                return model.run(samples)
            except Exception as exc:
                error = InferenceError(line, path, exc)
                with self._failure_lock:
                    if self.failure is None or line < self.failure.line:
                        self.failure = error
                raise error from exc

    def check_failure(self) -> None:
        with self._failure_lock:
            failure = self.failure
        if failure is not None:
            self.finish(before_line=failure.line)
            raise failure

    def _collect(self, path: Path) -> None:
        job = self.pending[path]
        try:
            self.results[path] = job.future.result()
        except InferenceError:
            self.finish(before_line=job.line)
            raise
        del self.pending[path]

    def submit(self, path: Path, line: int) -> None:
        self.check_failure()
        if path in self.results or path in self.pending:
            return

        # Reserve a worker or queue slot before allocating this file's samples.
        capacity = self.settings.num_workers + self.settings.queue_size
        if len(self.pending) == capacity:
            wait(
                [job.future for job in self.pending.values()],
                return_when=FIRST_COMPLETED,
            )
        for previous, job in list(self.pending.items()):
            if job.future.done():
                self._collect(previous)
        self.check_failure()
        try:
            prepared = prepare_audio(path, self.formats)
        except Exception as exc:
            self.finish(before_line=line)
            raise InferenceError(line, path, exc) from exc
        self.pending[path] = Pending(
            line, self.workers.submit(self._run, prepared, line, path)
        )

    def finish(self, before_line: int | None = None) -> dict[Path, dict[str, object]]:
        for path, job in list(self.pending.items()):
            if before_line is not None and job.line >= before_line:
                break
            self._collect(path)
        return self.results
