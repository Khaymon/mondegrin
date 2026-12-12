import base64
import random

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from mondegrin.alignment import align, words
from mondegrin.aspects.named_entity_presence import NamedEntityPresence
from mondegrin.comparison import AspectResult


def mention_counts(result):
    groups = [
        NamedEntityPresence.mentions(r)
        for g in result.groups.values()
        for r in g.records
    ]
    return sum(m.correct for group in groups for m in group), sum(map(len, groups))


def examples(group):
    candidates = [r for r in group if r.errors]
    for record in random.Random(42).sample(candidates, min(10, len(candidates))):
        _, edits = align(
            words(record.reference), words(record.prediction), traceback=True
        )
        mime = "audio/wav" if record.audio.suffix.lower() == ".wav" else "audio/mpeg"
        encoded = base64.b64encode(record.audio.read_bytes()).decode("ascii")
        yield {
            "record": record,
            "edits": edits,
            "audio_url": f"data:{mime};base64,{encoded}",
        }


def render(
    name: str, results: list[tuple[str, AspectResult]], excluded: int, minimum: int
) -> str:
    corpus_groups = results[0][1].groups.values() if results else ()
    errors = sum(g.errors for g in corpus_groups)
    words_total = sum(g.words for g in corpus_groups)
    findings = [
        (index, group_index, title, label, group)
        for index, (title, result) in enumerate(results, start=1)
        for group_index, (label, group) in enumerate(result.groups.items(), start=1)
        if label in result.problems
    ]
    findings.sort(
        key=lambda finding: (finding[-1].errors, len(finding[-1].records)), reverse=True
    )
    env = Environment(
        loader=PackageLoader("mondegrin", "templates"),
        autoescape=select_autoescape(("html",)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("report.html").render(
        name=name,
        results=results,
        findings=findings,
        examples=examples,
        name_aspect=NamedEntityPresence,
        mention_counts=mention_counts,
        minimum=minimum,
        excluded=excluded,
        errors=errors,
        words_total=words_total,
    )
