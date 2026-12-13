import os
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Lock
from unittest.mock import patch

import numpy as np
from helpers import fake_model

from mondegrin.audio import MONO_16K
from mondegrin.models.base import Resource
from mondegrin.models.pool import InferencePool, PoolSettings


class InferenceTests(unittest.TestCase):
    def test_dataset_cache_directory(self):
        dataset = Path("data/records.jsonl")
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(PoolSettings().cache_dir)
            self.assertEqual(
                PoolSettings.for_dataset(dataset).cache_dir,
                dataset.parent / ".mondegrin-cache",
            )
            os.environ["MONDEGRIN_POOL_CACHE_DIR"] = "custom"
            self.assertEqual(
                PoolSettings.for_dataset(dataset).cache_dir, Path("custom")
            )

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
            fake_model(MONO_16K, Resource.CPU, frozenset(), first),
            fake_model(MONO_16K, Resource.CPU, frozenset(), second),
        ]

        def prepare(path, formats):
            return {MONO_16K: np.array([int(path.name)])}

        with (
            patch("mondegrin.models.pool.prepare_audio", side_effect=prepare) as read,
            InferencePool(models, PoolSettings(num_workers=2, queue_size=0)) as pool,
        ):
            pool.submit(Path("1"), 1)
            self.assertTrue(second_model_started.wait(5))
            with self.assertRaisesRegex(ValueError, "Duplicate audio path"):
                pool.submit(Path("1"), 2)
            pool.submit(Path("2"), 3)
            pool.finish()
            with self.assertRaisesRegex(ValueError, "Duplicate audio path"):
                pool.submit(Path("1"), 4)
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
            pool.submit(Path("next"), capacity + 1)

        model = fake_model(MONO_16K, Resource.CPU, frozenset(), annotate)
        with (
            patch(
                "mondegrin.models.pool.prepare_audio",
                return_value={MONO_16K: np.zeros(3)},
            ) as read,
            InferencePool([model], settings) as pool,
            ThreadPoolExecutor(1) as producer,
        ):
            for i in range(1, capacity + 1):
                pool.submit(Path(str(i)), i)
            future = producer.submit(submit_next)
            self.assertTrue(started.wait(5))
            self.assertEqual(read.call_count, capacity)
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

        def prepare(path, formats):
            return {MONO_16K: np.array([int(path.name)])}

        models = [
            fake_model(MONO_16K, Resource.CPU, frozenset(), cpu),
            fake_model(MONO_16K, Resource.GPU, frozenset(), gpu),
        ]
        with (
            patch("mondegrin.models.pool.prepare_audio", side_effect=prepare) as read,
            InferencePool(models, PoolSettings(num_workers=2, queue_size=2)) as pool,
        ):
            pool.submit(Path("1"), 1)
            self.assertTrue(first_on_gpu.wait(5))
            for i in range(2, 5):
                pool.submit(Path(str(i)), i)
            pool.pending[Path("2")].add_done_callback(lambda _: later_failed.set())
            queued.set()
            self.assertTrue(later_failed.wait(5))
            with self.assertRaisesRegex(ValueError, "earliest failure") as error:
                pool.submit(Path("5"), 5)
            self.assertEqual(error.exception.line, 1)
            self.assertEqual(read.call_count, 4)
        self.assertEqual(cpu_lines, [1, 2])
        self.assertEqual(gpu_lines, [1])

    def test_same_model_serializes_and_releases_audio(self):
        refs, calls = [], []
        active = Lock()

        def prepare(path, formats):
            samples = np.zeros(3)
            refs.append(weakref.ref(samples))
            return {MONO_16K: samples}

        def annotate(samples):
            self.assertTrue(active.acquire(blocking=False))
            calls.append(1)
            active.release()
            return {}

        model = fake_model(MONO_16K, Resource.CPU, frozenset(), annotate)
        with (
            patch("mondegrin.models.pool.prepare_audio", prepare),
            InferencePool([model, model]) as pool,
        ):
            for i in range(8):
                pool.submit(Path(str(i)), i)
            pool.finish()
            self.assertEqual(len(calls), 16)
            self.assertTrue(all(ref() is None for ref in refs[:-1]))
        self.assertTrue(all(ref() is None for ref in refs))
