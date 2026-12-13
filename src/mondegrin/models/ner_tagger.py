"""Detect English reference names and score their recovery in predictions."""

import json
from bisect import bisect_left, bisect_right
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import ClassVar

import spacy
from pydantic import BaseModel, computed_field
from pydantic_settings import SettingsConfigDict

from mondegrin.alignment import align, word_matches, words
from mondegrin.models.base import ModelSettings, TextModel, TextModelInput
from mondegrin.records import TagMention


def score_mentions(
    reference: str, prediction: str, spans: list[tuple[int, int, str]]
) -> list[TagMention]:
    if not spans:
        return []
    tokens = list(word_matches(reference))
    starts = [token.start() for token in tokens]
    ends = [token.end() for token in tokens]
    ref_words = [token.group().casefold() for token in tokens]
    _, edits = align(ref_words, words(prediction), traceback=True)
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


class NERTaggerSettings(ModelSettings):
    model_config = SettingsConfigDict(env_prefix="MONDEGRIN_NER_TAGGER_")

    model: str = "en_core_web_sm"

    @computed_field
    @property
    def model_version(self) -> str:
        metadata = Path(self.model) / "meta.json"
        if metadata.is_file():
            return json.loads(metadata.read_text(encoding="utf-8"))["version"]
        try:
            return version(self.model)
        except PackageNotFoundError:
            raise ValueError(f"Missing spaCy model: {self.model}") from None


def load_tagger(model: str):
    return spacy.load(
        model,
        exclude=["tagger", "parser", "attribute_ruler", "lemmatizer"],
    )


class NERTaggerOutput(BaseModel):
    tag_mentions: list[TagMention]


class NERTagger(TextModel[NERTaggerOutput]):
    version: ClassVar[str] = "1"

    def __init__(self, settings: NERTaggerSettings | None = None):
        settings = settings or NERTaggerSettings()
        self.tagger = load_tagger(settings.model)

    def run(self, inputs: TextModelInput) -> NERTaggerOutput:
        spans = [
            (ent.start_char, ent.end_char, ent.label_)
            for ent in self.tagger(inputs.reference).ents
        ]
        return NERTaggerOutput(
            tag_mentions=score_mentions(inputs.reference, inputs.prediction, spans)
        )
