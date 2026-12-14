import tempfile
import unittest
from pathlib import Path

from helpers import record

from mondegrin.aspects import AudioLength, Partition, ReferenceLength
from mondegrin.config import AnalysisConfig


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

    def test_yaml_aspect_types_and_order(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.yaml"
            path.write_text(
                "aspects:\n  - type: audio_length\n    title: Duration\n  - type: audio_length\n"
                "  - type: reference_length\n    quantiles: [0.6]"
            )
            audio, default_audio, length = AnalysisConfig.from_yaml(path).aspects
            self.assertIsInstance(audio, AudioLength)
            self.assertEqual(audio.title, "Duration")
            self.assertEqual(default_audio.title, "Audio length")
            self.assertEqual(length.quantiles, [0.6])

    def test_invalid_yaml(self):
        entries = [
            (
                "min_group_size: 10\naspects: [{type: reference_length}]",
                "min_group_size",
            ),
            ("aspects: []", "aspects"),
            ("aspects: [", "config.yaml"),
            ("other: 1\naspects: [{type: reference_length}]", "other"),
            ("aspects: [{type: missing}]", "missing"),
            (
                "aspects: [{type: reference_length}, {type: reference_length}]",
                "aspects",
            ),
            ("aspects: [{type: reference_length, quantiles: [2]}]", "quantile"),
            ("aspects: [{type: reference_length, quantlie: 0.3}]", "quantlie"),
            ("aspects: [!!python/tuple []]", "config.yaml"),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.yaml"
            for body, hint in entries:
                with self.subTest(body=body):
                    path.write_text(body)
                    with self.assertRaisesRegex(ValueError, hint):
                        AnalysisConfig.from_yaml(path)

    def test_decile_ranges(self):
        aspect = ReferenceLength()
        p = aspect.group([record(i, i) for i in range(1, 11)])
        self.assertEqual(len(p.ranges), 10)
        self.assertEqual(p.ranges[0].q0, 0)
        self.assertEqual(
            (p.ranges[0].low, p.ranges[0].high, p.ranges[0].unit), (1, 1, "words")
        )
        self.assertEqual((p.ranges[-1].low, p.ranges[-1].high), (9, 10))
        tied = aspect.group([record(i, 1) for i in range(1, 11)])
        self.assertEqual(list(map(len, tied.groups.values())), [10] + [0] * 9)
        self.assertEqual([r.low for r in aspect.group([]).ranges], [None] * 10)
        self.assertEqual(
            ReferenceLength(quantiles=[0.9999999]).group([record(1, 1)]).ranges[0].q1,
            0.9999999,
        )
        with self.assertRaises(ValueError):
            Partition(groups=p.groups, ranges=[])

    def test_partition_must_cover_each_input_once(self):
        a, b = record(1, 2), record(2, 1)
        for groups in ({"A": [a]}, {"A": [a], "B": [a]}, {"A": [a, b, record(3, 1)]}):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                Partition(groups=groups).check_membership([a, b])

    def test_numeric_measurement_groups_tied_rates(self):
        from mondegrin.aspects.quantile import QuantileAspect

        class ErrorRate(QuantileAspect):
            title: str = "Error rate"
            unit = "fraction"

            def measure(self, record):
                return record.errors / record.length

        rows = [record(1, 2, 1), record(2, 4, 2), record(3, 1, 1)]
        partition = ErrorRate(quantiles=[0.5]).group(rows)
        self.assertEqual(list(partition.groups), ["[Q(0), Q(0.5)]", "(Q(0.5), Q(1)]"])
        self.assertEqual(partition.groups["[Q(0), Q(0.5)]"], rows[:2])
        self.assertEqual(partition.groups["(Q(0.5), Q(1)]"], rows[2:])
        self.assertEqual(partition.ranges[0].low, 0.5)
        self.assertEqual(partition.ranges[-1].high, 1.0)
