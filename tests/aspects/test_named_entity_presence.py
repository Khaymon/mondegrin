import unittest

from mondegrin.models.base import TextModelInput
from mondegrin.models.ner_tagger import NERTagger, score_mentions


class MentionScoreTests(unittest.TestCase):
    def test_partial_and_repeated_names(self):
        ref = "Alice called Acme Labs and Alice"
        spans = [(0, 5, "ORG"), (13, 22, "ORG"), (27, 32, "ORG")]
        mentions = score_mentions(ref, "Alice called Acme and Bob", spans)
        self.assertEqual([m.correct for m in mentions], [True, False, False])

    def test_boundary_and_internal_insertions(self):
        for hyp, correct in [("the acme labs here", True), ("acme new labs", False)]:
            mentions = score_mentions(
                "Acme—Labs!", hyp, [(0, 9, "ORG"), (9, 10, "ORG")]
            )
            self.assertEqual(
                [(m.text, m.correct) for m in mentions], [("Acme—Labs", correct)]
            )

    def test_default_install_tags_english_names(self):
        text = "Barack Obama visited London."
        mentions = (
            NERTagger()
            .run(TextModelInput(reference=text, prediction=text))
            .tag_mentions
        )
        self.assertIn(("Barack Obama", "PERSON"), [(m.text, m.label) for m in mentions])

    def test_casefold_expansion_preserves_offsets(self):
        mentions = score_mentions("Maße: Straße", "masse STRASSE", [(6, 12, "ORG")])
        self.assertTrue(mentions[0].correct)

    def test_empty_span_inside_word_is_ignored(self):
        self.assertEqual(score_mentions("Alice", "Alice", [(2, 2, "ORG")]), [])
