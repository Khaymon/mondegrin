import os
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Lock
from unittest.mock import patch

import numpy as np
from helpers import record
from pydantic import BaseModel

from mondegrin.audio import MONO_16K
from mondegrin.models.pool import InferencePool, InferenceTask, PoolSettings


class EmptyOutput(BaseModel):
    pass


def task(predict):
    def run(_record, audio):
        return EmptyOutput(**predict(audio.samples(MONO_16K)))

    return InferenceTask("audio", run)


def row(path, line):
    return record(line, 1).model_copy(update={"audio": path})


class InferenceTests(unittest.TestCase):
    def test_default_worker_count(self):
        with patch.dict(os.environ, clear=True):
            self.assertEqual(PoolSettings().num_workers, 4)

    def test_pool_settings(self):
        with patch.dict(
            os.environ,
            {"MONDEGRIN_POOL_NUM_WORKERS": "3", "MONDEGRIN_POOL_QUEUE_SIZE": "0"},
        ):
            with InferencePool([]) as pool:
                self.assertEqual(pool.settings.num_workers, 3)
                self.assertEqual(pool.settings.queue_size, 0)
            for values in ({"num_workers": 0}, {"queue_size": -1}):
                with self.assertRaises(ValueError):
                    PoolSettings(**values)

    def test_models_on_same_cpu_overlap_and_share_audio(self):
        barrier = Barrier(2, timeout=5)
        second_model_started = Event()
        seen = {"first": [], "second": []}

        def first(samples):
            seen["first"].append(samples)
            if int(samples[0]) == 2:
                barrier.wait()
            return {}

        def second(samples):
            seen["second"].append(samples)
            if int(samples[0]) == 1:
                second_model_started.set()
                barrier.wait()
            return {}

        models = [
            task(first),
            task(second),
        ]

        def prepare(path, **_kwargs):
            return np.array([[int(path.name)]]), 16000

        with (
            patch("mondegrin.audio.sf.read", side_effect=prepare) as read,
            InferencePool(models, PoolSettings(num_workers=2, queue_size=0)) as pool,
        ):
            pool.submit(row(Path("1"), 1))
            self.assertTrue(second_model_started.wait(5))
            with self.assertRaisesRegex(ValueError, "Duplicate audio path"):
                pool.submit(row(Path("1"), 2))
            pool.submit(row(Path("2"), 3))
            pool.finish()
            with self.assertRaisesRegex(ValueError, "Duplicate audio path"):
                pool.submit(row(Path("1"), 4))
            self.assertEqual(set(pool.finish()), {Path("1"), Path("2")})
        self.assertEqual(read.call_count, 2)
        self.assertEqual(len(seen["second"]), 2)
        self.assertEqual(list(map(id, seen["first"])), list(map(id, seen["second"])))

    def test_bounded_admission(self):
        for workers, queued in [(1, 0), (1, 3), (2, 1)]:
            with self.subTest(num_workers=workers, queue_size=queued):
                self.check_admission(
                    PoolSettings(num_workers=workers, queue_size=queued)
                )

    def check_admission(self, settings):
        capacity = settings.num_workers + settings.queue_size
        release = Event()
        started = Event()

        def annotate(samples):
            self.assertTrue(release.wait(5))
            return {}

        def submit_next():
            started.set()
            pool.submit(row(Path("next"), capacity + 1))

        model = task(annotate)
        with (
            patch(
                "mondegrin.audio.sf.read",
                return_value=(np.zeros((3, 1)), 16000),
            ) as read,
            InferencePool([model], settings) as pool,
            ThreadPoolExecutor(1) as producer,
        ):
            for i in range(1, capacity + 1):
                pool.submit(row(Path(str(i)), i))
            future = producer.submit(submit_next)
            self.assertTrue(started.wait(5))
            self.assertEqual(len(pool.pending), capacity)
            self.assertFalse(future.done())
            release.set()
            future.result(5)
            self.assertEqual(len(pool.finish()), capacity + 1)
            self.assertEqual(read.call_count, capacity + 1)

    def test_competing_failures_cancel_later_work(self):
        first_on_gpu, queued, later_failed = Event(), Event(), Event()
        cpu_lines, gpu_lines = [], []

        def cpu(samples):
            line = int(samples[0])
            cpu_lines.append(line)
            if line == 2:
                self.assertTrue(queued.wait(5))
                raise ValueError("later failure")
            return {}

        def gpu(samples):
            gpu_lines.append(int(samples[0]))
            first_on_gpu.set()
            self.assertTrue(later_failed.wait(5))
            raise ValueError("earliest failure")

        def prepare(path, **_kwargs):
            return np.array([[int(path.name)]]), 16000

        models = [
            task(cpu),
            task(gpu),
        ]
        with (
            patch("mondegrin.audio.sf.read", side_effect=prepare) as read,
            InferencePool(models, PoolSettings(num_workers=2, queue_size=2)) as pool,
        ):
            pool.submit(row(Path("1"), 1))
            self.assertTrue(first_on_gpu.wait(5))
            for i in range(2, 5):
                pool.submit(row(Path(str(i)), i))
            pool.pending[Path("2")].add_done_callback(lambda _: later_failed.set())
            queued.set()
            self.assertTrue(later_failed.wait(5))
            with self.assertRaisesRegex(ValueError, "earliest failure") as error:
                pool.submit(row(Path("5"), 5))
            self.assertEqual(error.exception.line, 1)
            self.assertEqual(read.call_count, 2)
        self.assertEqual(cpu_lines, [1, 2])
        self.assertEqual(gpu_lines, [1])

    def test_same_model_serializes_and_releases_audio(self):
        refs, calls = [], []
        active = Lock()

        def annotate(samples):
            refs.append(weakref.ref(samples))
            self.assertTrue(active.acquire(blocking=False))
            calls.append(1)
            active.release()
            return {}

        model = task(annotate)
        with (
            patch("mondegrin.audio.sf.read", return_value=(np.zeros((3, 1)), 16000)),
            InferencePool([model, model]) as pool,
        ):
            for i in range(1, 9):
                pool.submit(row(Path(str(i)), i))
            pool.finish()
            self.assertEqual(len(calls), 16)
            self.assertTrue(all(ref() is None for ref in refs[:-1]))
        self.assertTrue(all(ref() is None for ref in refs))
