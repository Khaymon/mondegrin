import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mondegrin.analysis import Record
from mondegrin.aspects import ASPECTS, Aspect, Partition, ReferenceLength
from mondegrin.config import load_aspects


def record(line, length, errors=0):
    return Record(line=line, audio=Path("clip.wav"), reference="да", prediction="да",
                  length=length, errors=errors)


class ByLine(Aspect):
    title = "Строки <тест>"

    def group(self, records):
        return Partition(rule="Остаток номера строки при делении на три", groups={
            f"Класс {i}": [r for r in records if r.line % 3 == i] for i in range(3)
        })


class AspectTests(unittest.TestCase):
    def test_ties_single_length_and_empty(self):
        for lengths, sizes in [([1, 2, 2, 5], [3, 1]), ([3]*4, [4, 0]), ([], [0, 0])]:
            with self.subTest(lengths=lengths):
                rows = [record(i, n) for i, n in enumerate(lengths, 1)]
                groups = ReferenceLength(quantile=.5).group(rows).groups
                self.assertEqual([len(g) for g in groups.values()], sizes)

    def test_yaml_registry_order(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(ASPECTS, by_line=ByLine):
            path = Path(d) / "config.yaml"
            path.write_text("aspects:\n  - name: by_line\n  - name: reference_length\n    quantile: 0.6")
            custom, length = load_aspects(path)
            self.assertIsInstance(custom, ByLine)
            self.assertEqual(length.quantile, .6)

    def test_invalid_yaml(self):
        entries = [
            ("aspects: []", "aspects"), ("aspects: [", "config.yaml"),
            ("other: 1\naspects: [{name: reference_length}]", "other"),
            ("aspects: [{name: missing}]", "missing"),
            ("aspects: [{name: reference_length}, {name: reference_length}]", "aspects"),
            ("aspects: [{name: reference_length, quantile: 2}]", "quantile"),
            ("aspects: [{name: reference_length, quantlie: 0.3}]", "quantlie"),
            ("aspects: [!!python/tuple []]", "config.yaml"),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.yaml"
            for body, hint in entries:
                with self.subTest(body=body):
                    path.write_text(body)
                    with self.assertRaisesRegex(ValueError, hint):
                        load_aspects(path)

    def test_yaml_errors_include_source_line(self):
        for body, line in [
            ("aspects: [{name: reference_length}]\naspects: [{name: other}]", 2),
            ("aspects:\n  - name: reference_length\n    quantile: 0.3\n    quantile: 0.7", 4),
            ("aspects:\n  - name: reference_length\n    quantile: 2026-02-31", 3),
        ]:
            with self.subTest(body=body), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "config.yaml"
                path.write_text(body)
                with self.assertRaises(ValueError) as error:
                    load_aspects(path)
                self.assertIn(str(path), str(error.exception))
                self.assertIn(f"line {line}", str(error.exception))

    def test_cutoff_description_preserves_configured_quantile(self):
        rule = ReferenceLength(quantile=.9999999).group([record(1, 1)]).rule
        self.assertIn("0.9999999", rule)

    def test_partition_must_cover_each_input_once(self):
        a, b = record(1, 2), record(2, 1)
        for groups in ({"A": [a]}, {"A": [a], "B": [a]}, {"A": [a, b, record(3, 1)]}):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                Partition(rule="test", groups=groups).check_membership([a, b])
