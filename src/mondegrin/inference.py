"""Bounded model inference with one serial executor per active device."""

from collections.abc import Collection
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from mondegrin.audio import prepare_audio
from mondegrin.models.registry import Adapter


class InferenceError(ValueError):
    def __init__(self, line: int, path: Path, cause: Exception):
        self.line = line
        super().__init__(f"{cause} (audio {path})")


@dataclass
class Pending:
    line: int
    futures: list[Future[dict[str, object]]]


class InferencePool(ExitStack):
    def __init__(self, adapters: Collection[Adapter], max_pending: int = 4):
        super().__init__()
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        self.adapters = adapters
        self.limit = max_pending
        self.formats = {adapter.input_format for adapter in adapters}
        self.workers = {}
        for resource in {adapter.resource for adapter in adapters}:
            worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix=resource)
            self.workers[resource] = worker
            self.callback(worker.shutdown, wait=True, cancel_futures=True)
        self.pending: dict[Path, Pending] = {}
        self.results: dict[Path, dict[str, object]] = {}

        self.failure: InferenceError | None = None
        self.lock = Lock()
        self.callback(self._cancel_pending)

    def _cancel_pending(self) -> None:
        for job in self.pending.values():
            for future in job.futures:
                future.cancel()

    def _run(
        self, adapter: Adapter, samples: np.ndarray, line: int, path: Path
    ) -> dict[str, object]:
        with self.lock:
            if self.failure is not None and line > self.failure.line:
                return {}
        try:
            return adapter.run(samples)
        except Exception as exc:
            error = InferenceError(line, path, exc)
            with self.lock:
                if self.failure is None or line < self.failure.line:
                    self.failure = error
            raise error from exc

    def check_failure(self) -> None:
        with self.lock:
            failure = self.failure
        if failure is not None:
            self.finish(before_line=failure.line)
            raise failure

    def _collect(self, path: Path) -> None:
        job = self.pending[path]
        fields = {}
        for future in job.futures:
            fields.update(future.result())
        del self.pending[path]
        self.results[path] = fields

    def submit(self, path: Path, line: int) -> None:
        # Every executor processes paths in submission order. Collecting that
        # prefix also reports the earliest failing row when workers disagree.
        self.check_failure()
        while self.pending:
            oldest = next(iter(self.pending))
            if not all(f.done() for f in self.pending[oldest].futures):
                break
            self._collect(oldest)
        if path in self.results or path in self.pending:
            return
        if len(self.pending) == self.limit:
            self._collect(next(iter(self.pending)))
        self.check_failure()
        try:
            prepared = prepare_audio(path, self.formats)
        except Exception as exc:
            self.finish(before_line=line)
            raise InferenceError(line, path, exc) from exc
        self.pending[path] = Pending(
            line,
            [
                self.workers[a.resource].submit(
                    self._run, a, prepared[a.input_format], line, path
                )
                for a in self.adapters
            ],
        )

    def finish(self, before_line: int | None = None) -> dict[Path, dict[str, object]]:
        for path, job in list(self.pending.items()):
            if before_line is not None and job.line >= before_line:
                break
            self._collect(path)
        return self.results
