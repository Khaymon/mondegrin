import base64
import random

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape
from pydantic import BaseModel

from .analysis import align, totals, words


class Group(BaseModel):
    label: str
    recordings: int
    words: int
    errors: int
    wer: float | None


def summarize(label, records):
    errors, length = totals(records)
    return Group(
        label=label,
        recordings=len(records),
        words=length,
        errors=errors,
        wer=errors / length if length else None,
    )


def examples(group):
    candidates = [r for r in group if r.errors]
    for record in random.Random(42).sample(candidates, min(10, len(candidates))):
        _, edits = align(words(record.reference), words(record.prediction), traceback=True)
        mime = "audio/wav" if record.audio.suffix.lower() == ".wav" else "audio/mpeg"
        encoded = base64.b64encode(record.audio.read_bytes()).decode("ascii")
        yield {
            "record": record,
            "edits": edits,
            "audio_url": f"data:{mime};base64,{encoded}",
        }


def render(name, comparison, excluded, q, minimum):
    cutoff, short, long, interval = comparison
    groups = [summarize("Короткие", short), summarize("Более длинные", long)]
    difference = groups[0].wer - groups[1].wer if short and long else None
    outcome = "insufficient"
    if interval is not None:
        low, high = interval
        if low > 0:
            outcome = "short"
        elif high < 0:
            outcome = "long"
        else:
            outcome = "inconclusive"

    env = Environment(
        loader=PackageLoader("mondegrin", "templates"),
        autoescape=select_autoescape(("html",)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("report.html").render(
        name=name, groups=groups, difference=difference, interval=interval, outcome=outcome,
        examples=examples(long if outcome == "long" else short), cutoff=cutoff,
        quantile=q, minimum=minimum, excluded=excluded,
    )
