import math
import unittest

from helpers import record

from mondegrin.aspects.lexical_rarity import LexicalRarity


class LexicalRarityTests(unittest.TestCase):
    def test_mean_idf_uses_document_frequency_and_token_mean(self):
        first, second = record(1, 3), record(2, 1)
        first.reference = "A, a b!"
        second.reference = "a"
        aspect = LexicalRarity(quantiles=[0.8])
        first_score, second_score = aspect.measures([first, second])
        self.assertAlmostEqual(first_score, math.log(2) / 3)
        self.assertEqual(second_score, 0)

        first.reference = "a"
        self.assertEqual(aspect.measures([first, second]), [0, 0])
        self.assertEqual(
            list(map(len, aspect.group([first, second]).groups.values())), [2, 0]
        )

    def test_empty_groups(self):
        self.assertEqual(list(LexicalRarity().group([]).groups.values()), [[]] * 10)
