"""Group English references by detected person and organization mentions."""

import re
import unicodedata
from bisect import bisect_left, bisect_right
from typing import Literal

from mondegrin.alignment import align, words
from mondegrin.aspects.base import Aspect, NameMention, Partition
from mondegrin.records import Record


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


class NamedEntityPresence(Aspect):
    type: Literal["named_entity_presence"] = "named_entity_presence"
    title = "Named-entity presence"

    def group(self, records: list[Record]) -> Partition:
        groups: dict[str, list[Record]] = {"Detected name": [], "No detected name": []}
        mentions = {}
        tagger = load_tagger()
        docs = tagger.pipe(record.reference for record in records)
        for record, doc in zip(records, docs, strict=True):
            spans = [
                (ent.start_char, ent.end_char)
                for ent in doc.ents
                if ent.label_ in {"PERSON", "ORG"}
            ]
            found = score_mentions(record.reference, record.prediction, spans)
            mentions[record.line] = found
            groups["Detected name" if found else "No detected name"].append(record)
        return Partition(
            rule="English person and organization names detected in the reference by spaCy.",
            groups=groups,
            name_mentions=mentions,
        )
