"""Bounded queue for concurrent audio and transcript inference."""

from collections.abc import Callable, Collection
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Literal

from pydantic import BaseModel, NonNegativeInt, PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

from mondegrin.audio import AudioProvider
from mondegrin.records import Annotations, Record


@dataclass(frozen=True, slots=True)
class InferenceTask:
    group: Literal["audio", "text"]
    run: Callable[[Record, AudioProvider], BaseModel]
    max_concurrency: int = 1

    def __post_init__(self):
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")


class PoolSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MONDEGRIN_POOL_")

    queue_size: NonNegativeInt = 2
    num_workers: PositiveInt = 4


class InferenceError(ValueError):
    def __init__(self, line: int, path: Path, cause: Exception):
        self.path = path
        self.line = line
        super().__init__(f"{cause} (audio {path})")


class InferencePool(ExitStack):
    def __init__(
        self,
        tasks: Collection[InferenceTask],
        settings: PoolSettings | None = None,
    ):
        super().__init__()
        self.settings = settings or PoolSettings()
        self.tasks = tuple(tasks)
        self._model_slots = {
            id(task): BoundedSemaphore(task.max_concurrency) for task in self.tasks
        }
        self.workers = ThreadPoolExecutor(max_workers=self.settings.num_workers)
        self.callback(self.workers.shutdown, wait=True, cancel_futures=True)
        self.pending: dict[Path, Future[Annotations]] = {}
        self.results: dict[Path, Annotations] = {}
        self.failure: InferenceError | None = None
        self._failure_lock = Lock()

    def _run(self, record: Record) -> Annotations:
        audio = AudioProvider(record.audio)
        fields = {"audio": {}, "text": {}}
        for task in self.tasks:
            with self._model_slots[id(task)]:
                with self._failure_lock:
                    if self.failure is not None and record.line > self.failure.line:
                        return Annotations()
                try:
                    output = task.run(record, audio)
                    fields[task.group].update(dict(output))
                except Exception as exc:
                    error = InferenceError(record.line, record.audio, exc)
                    with self._failure_lock:
                        if self.failure is None or record.line < self.failure.line:
                            self.failure = error
                    raise error from exc
        return Annotations.model_validate(fields)

    def check_failure(self) -> None:
        with self._failure_lock:
            failure = self.failure
        if failure is not None:
            self.finish(before_path=failure.path)
            raise failure

    def _collect(self, path: Path) -> None:
        job = self.pending[path]
        self.results[path] = job.result()
        del self.pending[path]

    def _reserve_slot(self) -> None:
        capacity = self.settings.num_workers + self.settings.queue_size
        if len(self.pending) == capacity:
            wait(
                self.pending.values(),
                return_when=FIRST_COMPLETED,
            )
        for previous, job in list(self.pending.items()):
            if job.done():
                self.check_failure()
                self._collect(previous)
        self.check_failure()

    def submit(self, record: Record) -> None:
        self.check_failure()
        path = record.audio
        if path in self.pending or path in self.results:
            raise ValueError(f"Duplicate audio path: {path}")
        self._reserve_slot()
        self.pending[path] = self.workers.submit(self._run, record)

    def finish(self, before_path: Path | None = None) -> dict[Path, Annotations]:
        for path in list(self.pending):
            if path == before_path:
                break
            self._collect(path)
        return self.results
