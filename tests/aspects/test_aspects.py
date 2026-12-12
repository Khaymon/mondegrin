import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from helpers import ByLine, record

from mondegrin.aspects import ASPECTS, Partition, ReferenceLength
from mondegrin.config import load_config


class AspectTests(unittest.TestCase):
    def test_quantile_groups_keep_ties_and_empty_bins(self):
        for quantiles, lengths, expected in [
            ([0.5], [1, 2, 2, 5], [[1, 2, 2], [5]]),
            ([0.5], [3] * 4, [[3] * 4, []]),
            (
                [0.25, 0.5, 0.75],
                [1, 2, 2, 2, 2, 5, 6, 8],
                [[1, 2, 2, 2, 2], [], [5], [6, 8]],
            ),
            ([0.25, 0.5, 0.75], [], [[], [], [], []]),
        ]:
            with self.subTest(lengths=lengths):
                rows = [record(i, n) for i, n in enumerate(lengths, 1)]
                partition = ReferenceLength(quantiles=quantiles).group(rows)
                partition.check_membership(rows)
                self.assertEqual(
                    [[r.length for r in group] for group in partition.groups.values()],
                    expected,
                )

    def test_quantiles_validate_order_and_bounds(self):
        for invalid in [[], [0], [1], [0.8, 0.2], [0.4, 0.4], [float("nan")], 0.25]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ReferenceLength(quantiles=invalid)

    def test_exact_nearest_rank_on_decimal_boundary(self):
        # In binary floating point, 0.14 * 100 is just above 14.
        rows = [record(i, i) for i in range(1, 101)]
        groups = ReferenceLength(quantiles=[0.14]).group(rows).groups
        self.assertEqual([len(g) for g in groups.values()], [14, 86])

    def test_yaml_registry_order(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(ASPECTS, by_line=ByLine):
            path = Path(d) / "config.yaml"
            path.write_text(
                "aspects:\n  - name: by_line\n  - name: reference_length\n    quantiles: [0.6]"
            )
            custom, length = load_config(path).aspects
            self.assertIsInstance(custom, ByLine)
            self.assertEqual(length.quantiles, [0.6])

    def test_invalid_yaml(self):
        entries = [
            (
                "min_group_size: 1\naspects: [{name: reference_length}]",
                "min_group_size",
            ),
            ("aspects: []", "aspects"),
            ("aspects: [", "config.yaml"),
            ("other: 1\naspects: [{name: reference_length}]", "other"),
            ("aspects: [{name: missing}]", "missing"),
            (
                "aspects: [{name: reference_length}, {name: reference_length}]",
                "aspects",
            ),
            ("aspects: [{name: reference_length, quantiles: [2]}]", "quantile"),
            ("aspects: [{name: reference_length, quantlie: 0.3}]", "quantlie"),
            ("aspects: [!!python/tuple []]", "config.yaml"),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.yaml"
            for body, hint in entries:
                with self.subTest(body=body):
                    path.write_text(body)
                    with self.assertRaisesRegex(ValueError, hint):
                        load_config(path)

    def test_yaml_errors_include_source_line(self):
        for body, line in [
            ("aspects: [{name: reference_length}]\naspects: [{name: other}]", 2),
            (
                "aspects:\n  - name: reference_length\n    quantiles: [0.3]\n    quantiles: [0.7]",
                4,
            ),
            ("aspects:\n  - name: reference_length\n    quantiles: [2026-02-31]", 3),
        ]:
            with self.subTest(body=body), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "config.yaml"
                path.write_text(body)
                with self.assertRaises(ValueError) as error:
                    load_config(path)
                self.assertIn(str(path), str(error.exception))
                self.assertIn(f"line {line}", str(error.exception))

    def test_cutoff_description_preserves_configured_quantile(self):
        rule = ReferenceLength(quantiles=[0.9999999]).group([record(1, 1)]).rule
        self.assertIn("0.9999999", rule)

    def test_partition_must_cover_each_input_once(self):
        a, b = record(1, 2), record(2, 1)
        for groups in ({"A": [a]}, {"A": [a], "B": [a]}, {"A": [a, b, record(3, 1)]}):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                Partition(rule="test", groups=groups).check_membership([a, b])

    def test_numeric_measurement_groups_tied_rates(self):
        from mondegrin.aspects.quantile import QuantileAspect

        class ErrorRate(QuantileAspect):
            title = "Error rate"
            description = "Word error rate per recording."

            def measure(self, record):
                return record.errors / record.length

        rows = [record(1, 2, 1), record(2, 4, 2), record(3, 1, 1)]
        partition = ErrorRate(quantiles=[0.5]).group(rows)
        self.assertEqual(list(partition.groups), ["[Q(0), Q(0.5)]", "(Q(0.5), Q(1)]"])
        self.assertEqual(partition.groups["[Q(0), Q(0.5)]"], rows[:2])
        self.assertEqual(partition.groups["(Q(0.5), Q(1)]"], rows[2:])
        self.assertIn("Q(0) = 0.5", partition.rule)
        self.assertIn("Q(1) = 1.0", partition.rule)
