import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from pydantic import ValidationError

from mondegrin.models.base import ModelSettings
from mondegrin.models.cache import (
    CachedModelWrapper,
    CacheKey,
    ModelCache,
    ModelCacheSettings,
)
from mondegrin.models.dnsmos import DNSMOSSettings
from mondegrin.models.overlap import OverlapDetectorOutput


class CacheTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "nested" / "predictions.sqlite3"

    def test_cache_settings(self):
        with patch.dict(os.environ, clear=True):
            settings = ModelCacheSettings()
            self.assertEqual(settings.batch_size, 128)
            self.assertEqual(settings.timeout, 30)
            self.assertEqual(
                settings.path_for_dataset(Path("data/sample.jsonl")),
                Path("data/.mondegrin-cache.sqlite3"),
            )
            with self.assertRaises(ValidationError):
                ModelCacheSettings(batch_size=0)
            with self.assertRaises(ValidationError):
                ModelCacheSettings(timeout=-1)

    def test_cache_environment(self):
        with patch.dict(
            os.environ,
            MONDEGRIN_CACHE_PATH=str(self.path),
            MONDEGRIN_CACHE_BATCH_SIZE="2",
            MONDEGRIN_CACHE_TIMEOUT="1.5",
        ):
            settings = ModelCacheSettings()
            self.assertEqual(settings.timeout, 1.5)
            self.assertEqual(settings.batch_size, 2)
            self.assertEqual(settings.path_for_dataset(Path("sample.jsonl")), self.path)

    def test_digest_tracks_only_declared_settings(self):
        weights = self.path.with_name("weights.onnx")
        weights.parent.mkdir()
        weights.write_bytes(b"first")
        settings = DNSMOSSettings(model_path=weights, device="cpu")
        original = settings.digest
        self.assertEqual(
            original, DNSMOSSettings(device="CPU", model_path=weights).digest
        )
        self.assertNotEqual(
            original, DNSMOSSettings(model_path=weights, device="gpu").digest
        )
        with self.assertRaises(ValidationError):
            settings.model_path = Path("other")
        weights.write_bytes(b"second")
        self.assertEqual(
            original, DNSMOSSettings(model_path=weights, device="cpu").digest
        )

    def test_interrupted_run_and_corrupt_entry(self):
        output = OverlapDetectorOutput(overlapping_speech_ratio=0.25)
        factory = Mock()
        factory.return_value.run.side_effect = [output, RuntimeError("interrupted")]
        digest = ModelSettings().digest
        with (
            patch.dict(os.environ, MONDEGRIN_CACHE_PATH=str(self.path)),
            closing(ModelCache(Path("data.jsonl"))) as cache,
        ):
            wrapper = CachedModelWrapper(
                cache, "overlap", "1", digest, factory, OverlapDetectorOutput
            )
            self.assertEqual(wrapper.run("first", Mock()), output)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                wrapper.run("second", Mock())
            factory.assert_called_once_with()

        settings = ModelCacheSettings(path=self.path)
        with closing(ModelCache(Path("data.jsonl"), settings)) as cache:
            factory = Mock()
            factory.return_value.run.return_value = output
            wrapper = CachedModelWrapper(
                cache, "overlap", "1", digest, factory, OverlapDetectorOutput
            )
            get_input = Mock()
            self.assertEqual(wrapper.run("first", get_input), output)
            factory.assert_not_called()
            get_input.assert_not_called()
            self.assertIsNone(cache.load(CacheKey("second", "overlap", "1", digest)))
            key = CacheKey("first", "overlap", "1", digest)
            for broken in ("{", '{"overlapping_speech_ratio":2}'):
                cache.save(key, broken)
                self.assertEqual(wrapper.run("first", get_input), output)
                self.assertEqual(cache.load(key), output.model_dump_json())
            self.assertEqual(get_input.call_count, 2)

    def test_concurrent_writes_commit_at_batch_boundary_and_close(self):
        settings = ModelCacheSettings(path=self.path, batch_size=16)
        keys = [CacheKey(str(i), "vad", "1", "settings") for i in range(17)]
        with closing(ModelCache(Path("data.jsonl"), settings)) as reader:
            with closing(ModelCache(Path("data.jsonl"), settings)) as cache:

                def write(key):
                    cache.save(key, key.row_hash)
                    return cache.load(key)

                with ThreadPoolExecutor(4) as workers:
                    self.assertEqual(
                        list(workers.map(write, keys[:15])),
                        [key.row_hash for key in keys[:15]],
                    )
                self.assertIsNone(reader.load(keys[0]))
                cache.save(keys[15], "15")
                for key in keys[:16]:
                    self.assertEqual(reader.load(key), key.row_hash)

                cache.save(keys[16], "16")
                cache.save(keys[0], "updated")
                self.assertEqual(cache.load(keys[0]), "updated")
                self.assertEqual(reader.load(keys[0]), "0")
                self.assertIsNone(reader.load(keys[16]))
            self.assertEqual(reader.load(keys[0]), "updated")
            self.assertEqual(reader.load(keys[16]), "16")
