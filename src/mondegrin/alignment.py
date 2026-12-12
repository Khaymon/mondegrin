"""Word normalization and Levenshtein alignment."""

import re
import unicodedata


def word_matches(text: str):
    """Match words at their original offsets, before case folding can expand them."""
    separated = "".join(
        " " if unicodedata.category(c).startswith("P") else c for c in text
    )
    return re.finditer(r"\S+", separated)


def words(text: str) -> list[str]:
    return [match.group().casefold() for match in word_matches(text)]


def align(reference, prediction, *, traceback=False):
    """Levenshtein distance; retain backpointers only for displayed examples."""
    previous = list(range(len(prediction) + 1))
    steps = []
    for i, ref in enumerate(reference, 1):
        row = [i]
        directions = bytearray()
        for j, hyp in enumerate(prediction, 1):
            diagonal = previous[j - 1] + (ref != hyp)
            deletion = previous[j] + 1
            insertion = row[-1] + 1
            best = min(diagonal, deletion, insertion)
            row.append(best)
            if traceback:
                directions.append(
                    0 if best == diagonal else 1 if best == deletion else 2
                )
        previous = row
        if traceback:
            steps.append(directions)
    edits = _trace_edits(reference, prediction, steps) if traceback else []
    return previous[-1], edits


def _trace_edits(reference, prediction, steps):
    edits = []
    i, j = len(reference), len(prediction)
    while i or j:
        if i and (not j or steps[i - 1][j - 1] == 1):
            i -= 1
            edits.append((reference[i], None))
        elif j and (not i or steps[i - 1][j - 1] == 2):
            j -= 1
            edits.append((None, prediction[j]))
        else:
            i -= 1
            j -= 1
            edits.append((reference[i], prediction[j]))
    edits.reverse()
    return edits
