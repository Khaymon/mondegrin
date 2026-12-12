import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch

import numpy as np

from mondegrin.audio import MONO_16K
from mondegrin.inference import InferencePool
from mondegrin.models.registry import Adapter


class InferenceTests(unittest.TestCase):
    def test_overlap_shared_audio_and_deduplication(self):
        barrier = Barrier(2, timeout=5)
        seen = []

        def annotate(samples):
            seen.append(samples)
            barrier.wait()
            return {}

        adapters = [
            Adapter(MONO_16K, resource, frozenset(), annotate)
            for resource in ("cpu", "gpu")
        ]
        samples = np.zeros(3)
        path = Path("clip")
        with (
            patch(
                "mondegrin.inference.prepare_audio", return_value={MONO_16K: samples}
            ) as read,
            InferencePool(adapters) as pool,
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

        adapter = Adapter(MONO_16K, "cpu", frozenset(), annotate)
        with (
            patch(
                "mondegrin.inference.prepare_audio",
                return_value={MONO_16K: np.zeros(3)},
            ) as read,
            InferencePool([adapter]) as pool,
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
