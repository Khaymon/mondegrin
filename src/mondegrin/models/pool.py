"""Bounded queue for concurrent audio and transcript inference."""

from collections.abc import Collection
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np
from pydantic import NonNegativeInt, PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

from mondegrin.audio import AudioFormat, prepare_audio
from mondegrin.models.base import AudioModel, AudioModelInput, TextModel, TextModelInput
from mondegrin.records import Annotations


class PoolSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MONDEGRIN_POOL_")

    queue_size: NonNegativeInt = 2
    num_workers: PositiveInt = 2
    cache_dir: Path | None = None

    @classmethod
    def for_dataset(cls, path: Path) -> "PoolSettings":
        settings = cls()
        if settings.cache_dir is None:
            settings.cache_dir = path.parent / ".mondegrin-cache"
        return settings


class InferenceError(ValueError):
    def __init__(self, line: int, path: Path, cause: Exception):
        self.path = path
        self.line = line
        super().__init__(f"{cause} (audio {path})")


class InferencePool(ExitStack):
    def __init__(
        self,
        models: Collection[AudioModel | TextModel],
        settings: PoolSettings | None = None,
    ):
        super().__init__()
        self.settings = settings or PoolSettings()
        self.models = tuple(models)
        self._model_locks = {id(model): Lock() for model in models}
        self.workers = ThreadPoolExecutor(max_workers=self.settings.num_workers)
        self.callback(self.workers.shutdown, wait=True, cancel_futures=True)
        self.pending: dict[Path, Future[Annotations]] = {}
        self.results: dict[Path, Annotations] = {}
        self.failure: InferenceError | None = None
        self._failure_lock = Lock()

    def _run(
        self,
        prepared: dict[AudioFormat, np.ndarray],
        cached_audio: dict[int, dict],
        cache_dir: Path | None,
        target: str,
        prediction: str,
        line: int,
        path: Path,
    ) -> Annotations:
        audio_fields = {}
        text_fields = {}
        for model in self.models:
            if id(model) in cached_audio:
                audio_fields.update(cached_audio[id(model)])
                continue
            with self._model_locks[id(model)]:
                with self._failure_lock:
                    if self.failure is not None and line > self.failure.line:
                        return Annotations()
                try:
                    if isinstance(model, AudioModel):
                        audio = AudioModelInput(samples=prepared[model.audio_format])
                        audio_fields.update(model.run(audio, cache_dir=cache_dir))
                    else:
                        text = TextModelInput(target=target, prediction=prediction)
                        text_fields.update(model.run(text, cache_dir=cache_dir))
                except Exception as exc:
                    error = InferenceError(line, path, exc)
                    with self._failure_lock:
                        if self.failure is None or line < self.failure.line:
                            self.failure = error
                    raise error from exc
        return Annotations.model_validate({"audio": audio_fields, "text": text_fields})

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

    def submit(
        self, path: Path, line: int, target: str = "", prediction: str = ""
    ) -> None:
        self.check_failure()
        if path in self.pending or path in self.results:
            raise ValueError(f"Duplicate audio path: {path}")
        self._reserve_slot()
        cache_dir = self.settings.cache_dir
        cached_audio = {}
        formats = set()
        try:
            if cache_dir is not None:
                cache_dir = cache_dir / sha256(bytes(path.resolve())).hexdigest()
            for model in self.models:
                if not isinstance(model, AudioModel):
                    continue
                cached = model.cached_predictions(cache_dir)
                if cached is None:
                    formats.add(model.audio_format)
                else:
                    cached_audio[id(model)] = cached
            prepared = prepare_audio(path, formats) if formats else {}
        except Exception as exc:
            self.finish()
            raise InferenceError(line, path, exc) from exc
        self.pending[path] = self.workers.submit(
            self._run, prepared, cached_audio, cache_dir, target, prediction, line, path
        )

    def finish(self, before_path: Path | None = None) -> dict[Path, Annotations]:
        for path in list(self.pending):
            if path == before_path:
                break
            self._collect(path)
        return self.results
