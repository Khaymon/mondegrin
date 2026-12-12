import unittest

from aspects.test_aspects import record

from mondegrin.aspects import Partition, ReferenceLength
from mondegrin.comparison import compare_partition


def compare(*groups):
    line = 0
    data = {}
    for label, entries in groups:
        data[label] = []
        for length, errors in entries:
            line += 1
            data[label].append(record(line, length, errors))
    return compare_partition(Partition(rule="test", groups=data), minimum=10)


class ComparisonTests(unittest.TestCase):
    def test_pooled_complement_and_corrected_intervals(self):
        result = compare(
            ("A", [(1, 1)] * 10), ("B", [(2, 0)] * 10), ("C", [(10, 1)] * 10)
        )
        self.assertAlmostEqual(result.tests[0].difference, 1 - 10 / 120)
        self.assertEqual(result.tests[0].other_size, 20)
        self.assertEqual(result.problems, ["A"])
        self.assertEqual(result.repetitions, 15000)
        self.assertAlmostEqual(result.confidence, 1 - 0.05 / 3)

    def test_binary_with_empty_group_and_negative_difference(self):
        result = compare(("empty", []), ("A", [(1, 0)] * 10), ("B", [(1, 1)] * 10))
        self.assertEqual(len(result.groups), 3)
        self.assertEqual(len(result.tests), 1)
        self.assertEqual(result.problems, ["B"])
        self.assertEqual(result.repetitions, 5000)
        self.assertEqual(result.tests[0].interval, (-1, -1))

    def test_unavailable_and_inconclusive(self):
        for size in (0, 1, 9):
            result = compare(("A", [(1, 0)] * size), ("B", [(1, 1)] * 10))
            self.assertEqual(result.problems, [])
            self.assertIsNone(result.confidence)
            self.assertTrue(all(c.interval is None for c in result.tests))
        result = compare(("A", [(1, 0)] * 10), ("B", [(1, 0)] * 10))
        self.assertEqual(result.tests[0].interval, (0, 0))
        self.assertEqual(result.problems, [])

    def test_correction_counts_only_eligible_tests(self):
        result = compare(("A", [(1, 0)] * 10), ("B", [(1, 1)] * 10), ("C", [(1, 1)]))
        self.assertEqual(result.repetitions, 10000)
        self.assertIsNone(result.tests[-1].interval)

    def test_original_binary_bootstrap_interval(self):
        entries = [(1, 1)] * 6 + [(2, 0)] * 4 + [(4, 2)] * 4 + [(5, 1)] * 6
        rows = [record(i, n, e) for i, (n, e) in enumerate(entries, 1)]
        result = compare_partition(ReferenceLength(quantiles=[0.5]).group(rows), 10)
        self.assertEqual(
            result.tests[0].interval, (-0.15686274509803919, 0.5138339920948617)
        )
