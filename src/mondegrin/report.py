import base64
import random

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from .analysis import align, words
from .comparison import AspectResult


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


def render(name: str, results: list[tuple[str, AspectResult]], excluded: int, minimum: int) -> str:
    findings = [
        (index, group_index, title, label, len(group.records))
        for index, (title, result) in enumerate(results, start=1)
        for group_index, (label, group) in enumerate(result.groups.items(), start=1)
        if label in result.problems
    ]
    findings.sort(key=lambda finding: finding[-1], reverse=True)
    env = Environment(
        loader=PackageLoader("mondegrin", "templates"),
        autoescape=select_autoescape(("html",)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("report.html").render(
        name=name, results=results, findings=findings, examples=examples,
        minimum=minimum, excluded=excluded,
    )
