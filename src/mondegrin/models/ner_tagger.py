"""Detect English reference names and score their recovery in predictions."""

import re
import unicodedata
from bisect import bisect_left, bisect_right

import spacy
from pydantic_settings import BaseSettings, SettingsConfigDict

from mondegrin.alignment import align, words
from mondegrin.models.base import TextModel
from mondegrin.records import TagMention


def score_mentions(
    reference: str, prediction: str, spans: list[tuple[int, int, str]]
) -> list[TagMention]:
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
    for start, end, label in spans:
        if end <= start:
            continue
        first = bisect_right(ends, start)
        stop = bisect_left(starts, end)
        if first >= stop:
            continue
        columns = edits[ref_columns[first] : ref_columns[stop - 1] + 1]
        mentions.append(
            TagMention(
                label=label,
                text=reference[start:end],
                correct=all(ref == hyp for ref, hyp in columns),
            )
        )
    return mentions


class NERTaggerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MONDEGRIN_NER_TAGGER_")

    model: str = "en_core_web_sm"


def load_tagger(model: str):
    return spacy.load(
        model,
        exclude=["tagger", "parser", "attribute_ruler", "lemmatizer"],
    )


class NERTagger(TextModel):
    fields = frozenset({"tag_mentions"})

    def __init__(self, settings: NERTaggerSettings | None = None):
        settings = settings or NERTaggerSettings()
        self.tagger = load_tagger(settings.model)

    def annotate(self, target: str, prediction: str) -> dict[str, object]:
        spans = [
            (ent.start_char, ent.end_char, ent.label_)
            for ent in self.tagger(target).ents
        ]
        return {"tag_mentions": score_mentions(target, prediction, spans)}
