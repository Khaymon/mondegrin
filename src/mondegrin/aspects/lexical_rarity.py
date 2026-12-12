import math
from collections import Counter
from typing import Literal

from pydantic import Field

from mondegrin.alignment import words
from mondegrin.aspects.quantile import CorpusQuantileAspect, Quantiles
from mondegrin.records import Record


class LexicalRarity(CorpusQuantileAspect):
    type: Literal["lexical_rarity"] = "lexical_rarity"
    title = "Lexical rarity"
    description = "Mean word IDF in the reference. Higher scores indicate rarer vocabulary in this corpus."
    quantiles: Quantiles = Field(default_factory=lambda: [0.8], min_length=1)

    def measures(self, records: list[Record]) -> list[float]:
        references = [words(record.reference) for record in records]
        frequencies = Counter(word for tokens in references for word in set(tokens))
        idf = {
            word: math.log(len(records) / count) for word, count in frequencies.items()
        }
        return [
            math.fsum(idf[word] for word in tokens) / len(tokens)
            for tokens in references
        ]
