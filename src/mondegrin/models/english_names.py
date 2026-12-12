"""Detect English reference names and score their recovery in predictions."""

import re
import unicodedata
from bisect import bisect_left, bisect_right

from mondegrin.alignment import align, words
from mondegrin.models.base import TextModel
from mondegrin.records import NameMention


def score_mentions(
    reference: str, prediction: str, spans: list[tuple[int, int]]
) -> list[NameMention]:
    if not spans:
        return []
    # Keep one character per source character so offsets survive casefold expansions.
    separated = "".join(
        " " if unicodedata.category(c).startswith("P") else c for c in reference
    )
    tokens = list(re.finditer(r"\S+", separated))
    starts = [token.start() for token in tokens]
    ends = [token.end() for token in tokens]
    _, edits = align(words(reference), words(prediction), traceback=True)
    ref_columns = [i for i, (ref, _) in enumerate(edits) if ref is not None]
    mentions = []
    for start, end in spans:
        if end <= start:
            continue
        first = bisect_right(ends, start)
        stop = bisect_left(starts, end)
        if first >= stop:
            continue
        columns = edits[ref_columns[first] : ref_columns[stop - 1] + 1]
        mentions.append(
            NameMention(
                text=reference[start:end],
                correct=all(ref == hyp for ref, hyp in columns),
            )
        )
    return mentions


def load_tagger():
    try:
        import en_core_web_sm
    except ImportError as exc:
        raise ValueError(
            "English name tagging requires the names extra. Run uv sync --extra names "
            "and analyze with uv run --extra names."
        ) from exc
    return en_core_web_sm.load(
        exclude=["tagger", "parser", "attribute_ruler", "lemmatizer"]
    )


class EnglishNameTagger(TextModel):
    fields = frozenset({"name_mentions"})

    def __init__(self):
        self.tagger = load_tagger()

    def annotate(self, target: str, prediction: str) -> dict[str, object]:
        spans = [
            (ent.start_char, ent.end_char)
            for ent in self.tagger(target).ents
            if ent.label_ in {"PERSON", "ORG"}
        ]
        return {"name_mentions": score_mentions(target, prediction, spans)}
