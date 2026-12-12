import os
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, get_ident
from unittest.mock import patch

import numpy as np
from helpers import FakeModel

from mondegrin.audio import MONO_16K
from mondegrin.models.pool import InferencePool


class InferenceTests(unittest.TestCase):
    def test_pool_settings(self):
        with patch.dict(os.environ):
            os.environ.pop("MONDEGRIN_POOL_MAX_PENDING", None)
            with InferencePool([]) as pool:
                self.assertEqual(pool.limit, 4)
            os.environ["MONDEGRIN_POOL_MAX_PENDING"] = "2"
            with InferencePool([]) as pool:
                self.assertEqual(pool.limit, 2)
            with InferencePool([], max_pending=1) as pool:
                self.assertEqual(pool.limit, 1)
            os.environ["MONDEGRIN_POOL_MAX_PENDING"] = "0"
            with self.assertRaisesRegex(ValueError, "max_pending"):
                InferencePool([])

    def test_overlap_shared_audio_and_deduplication(self):
        barrier = Barrier(2, timeout=5)
        seen = []

        def annotate(samples):
            seen.append(samples)
            barrier.wait()
            return {}

        models = [
            FakeModel(MONO_16K, resource, frozenset(), annotate)
            for resource in ("cpu", "gpu")
        ]
        samples = np.zeros(3)
        path = Path("clip")
        with (
            patch(
                "mondegrin.models.pool.prepare_audio",
                return_value={MONO_16K: samples},
            ) as read,
            InferencePool(models) as pool,
        ):
            pool.submit(path, 1)
            pool.submit(path, 2)
            pool.finish()
            pool.submit(path, 3)
            self.assertEqual(pool.finish(), {path: {}})
        read.assert_called_once()
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(item is samples for item in seen))

    def test_bounded_admission(self):
        release = Event()
        started = Event()

        def annotate(samples):
            self.assertTrue(release.wait(5))
            return {}

        def submit_fifth():
            started.set()
            pool.submit(Path("5"), 5)

        model = FakeModel(MONO_16K, "cpu", frozenset(), annotate)
        with (
            patch(
                "mondegrin.models.pool.prepare_audio",
                return_value={MONO_16K: np.zeros(3)},
            ) as read,
            InferencePool([model], max_pending=4) as pool,
            ThreadPoolExecutor(1) as producer,
        ):
            for i in range(1, 5):
                pool.submit(Path(str(i)), i)
            future = producer.submit(submit_fifth)
            self.assertTrue(started.wait(5))
            self.assertEqual(read.call_count, 4)
            self.assertFalse(future.done())
            release.set()
            future.result(5)
            self.assertEqual(len(pool.finish()), 5)
            self.assertEqual(read.call_count, 5)

    def test_failed_gpu_stops_admission_while_cpu_is_busy(self):
        release = Event()
        failed = Event()

        def cpu(samples):
            release.wait(5)
            return {}

        def gpu(samples):
            raise ValueError("gpu failed")

        models = [
            FakeModel(MONO_16K, "cpu", frozenset(), cpu),
            FakeModel(MONO_16K, "gpu", frozenset(), gpu),
        ]
        with (
            patch(
                "mondegrin.models.pool.prepare_audio",
                return_value={MONO_16K: np.zeros(3)},
            ) as read,
            InferencePool(models) as pool,
        ):
            try:
                pool.submit(Path("first"), 1)
                pool.pending[Path("first")].futures[1].add_done_callback(
                    lambda _: failed.set()
                )
                self.assertTrue(failed.wait(5))
                with self.assertRaisesRegex(ValueError, "gpu failed"):
                    pool.submit(Path("later"), 2)
                read.assert_called_once()
            finally:
                release.set()

    def test_competing_failures_cancel_later_work(self):
        queued, later_failed = Event(), Event()
        cpu_lines, gpu_lines = [], []

        def cpu(samples):
            cpu_lines.append(int(samples[0]))
            self.assertTrue(later_failed.wait(5))
            raise ValueError("earliest failure")

        def gpu(samples):
            line = int(samples[0])
            gpu_lines.append(line)
            if line == 2:
                self.assertTrue(queued.wait(5))
                raise ValueError("later failure")
            return {}

        def prepare(path, formats):
            return {MONO_16K: np.array([int(path.name)])}

        models = [
            FakeModel(MONO_16K, "cpu", frozenset(), cpu),
            FakeModel(MONO_16K, "gpu", frozenset(), gpu),
        ]
        with (
            patch("mondegrin.models.pool.prepare_audio", prepare),
            InferencePool(models, max_pending=4) as pool,
        ):
            for i in range(1, 5):
                pool.submit(Path(str(i)), i)
            pool.pending[Path("2")].futures[1].add_done_callback(
                lambda _: later_failed.set()
            )
            queued.set()
            with self.assertRaisesRegex(ValueError, "earliest failure") as error:
                pool.finish()
            self.assertEqual(error.exception.line, 1)
        self.assertEqual(cpu_lines, [1])
        self.assertEqual(gpu_lines, [1, 2])

    def test_single_resource_serializes_and_releases_audio(self):
        refs, threads = [], []

        def prepare(path, formats):
            samples = np.zeros(3)
            refs.append(weakref.ref(samples))
            return {MONO_16K: samples}

        def annotate(samples):
            threads.append(get_ident())
            return {}

        model = FakeModel(MONO_16K, "cpu", frozenset(), annotate)
        with (
            patch("mondegrin.models.pool.prepare_audio", prepare),
            InferencePool([model, model]) as pool,
        ):
            for i in range(8):
                pool.submit(Path(str(i)), i)
            pool.finish()
            self.assertEqual(len(threads), 16)
            self.assertEqual(len(set(threads)), 1)
            self.assertTrue(all(ref() is None for ref in refs[:-1]))
        self.assertTrue(all(ref() is None for ref in refs))
