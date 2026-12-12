"""Bounded queue for concurrent audio and transcript inference."""

from collections.abc import Callable, Collection
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from threading import Lock

from pydantic import NonNegativeInt, PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

from mondegrin.audio import prepare_audio
from mondegrin.models.base import AudioModel, TextModel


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
        self,
        models: Collection[AudioModel | TextModel],
        settings: PoolSettings | None = None,
    ):
        super().__init__()
        self.settings = settings or PoolSettings()
        self.audio_models = [m for m in models if isinstance(m, AudioModel)]
        self.text_models = [m for m in models if isinstance(m, TextModel)]
        self.formats = {model.input_format for model in self.audio_models}
        self._model_locks = {id(model): Lock() for model in models}
        self.workers = ThreadPoolExecutor(max_workers=self.settings.num_workers)
        self.callback(self.workers.shutdown, wait=True, cancel_futures=True)
        self.pending: dict[Path | int, Pending] = {}
        self.results: dict[Path | int, dict[str, object]] = {}
        self.failure: InferenceError | None = None
        self._failure_lock = Lock()

    def _run(
        self,
        calls: list[tuple[Lock, Callable[[], dict[str, object]]]],
        line: int,
        path: Path,
    ) -> dict[str, object]:
        fields = {}
        for lock, infer in calls:
            with lock:
                with self._failure_lock:
                    if self.failure is not None and line > self.failure.line:
                        return {}
                try:
                    fields.update(infer())
                except Exception as exc:
                    error = InferenceError(line, path, exc)
                    with self._failure_lock:
                        if self.failure is None or line < self.failure.line:
                            self.failure = error
                    raise error from exc
        return fields

    def check_failure(self) -> None:
        with self._failure_lock:
            failure = self.failure
        if failure is not None:
            self.finish(before_line=failure.line)
            raise failure

    def _collect(self, path: Path | int) -> None:
        job = self.pending[path]
        self.results[path] = job.future.result()
        del self.pending[path]

    def _reserve_slot(self) -> None:
        capacity = self.settings.num_workers + self.settings.queue_size
        if len(self.pending) == capacity:
            wait(
                [job.future for job in self.pending.values()],
                return_when=FIRST_COMPLETED,
            )
        for previous, job in list(self.pending.items()):
            if job.future.done():
                self.check_failure()
                self._collect(previous)
        self.check_failure()

    def submit(
        self, path: Path, line: int, target: str = "", prediction: str = ""
    ) -> None:
        self.check_failure()
        if self.audio_models and path not in self.results and path not in self.pending:
            self._reserve_slot()
            try:
                prepared = prepare_audio(path, self.formats)
            except Exception as exc:
                self.finish(before_line=line)
                raise InferenceError(line, path, exc) from exc
            calls = [
                (self._model_locks[id(m)], partial(m.run, prepared[m.input_format]))
                for m in self.audio_models
            ]
            self.pending[path] = Pending(
                line, self.workers.submit(self._run, calls, line, path)
            )
        if self.text_models:
            self._reserve_slot()
            calls = [
                (self._model_locks[id(m)], partial(m.run, target, prediction))
                for m in self.text_models
            ]
            self.pending[line] = Pending(
                line, self.workers.submit(self._run, calls, line, path)
            )

    def finish(
        self, before_line: int | None = None
    ) -> dict[Path | int, dict[str, object]]:
        for path, job in list(self.pending.items()):
            if before_line is not None and job.line >= before_line:
                break
            self._collect(path)
        return self.results
