# English named-entity presence implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Compare WER by detected name presence and report exact mention recovery.

**Architecture:** Keep mention results on the named-entity partition keyed by recording line. Carry that optional metadata to the aspect result so other aspects and existing callers keep their current behavior.

**Tech Stack:** Python 3.13+, spaCy, en_core_web_sm, Pydantic and Jinja.

**Spec:** [Approved design](../specs/2026-12-12-named-entity-presence-design.md)

## Global constraints

Tag original English reference text locally. Count PERSON and ORG only. Use existing word normalization, deterministic alignment and group comparison. Each occurrence counts once. The aspect is opt-in.

## Review focus

- Repeated names with only one correctly aligned occurrence.
- Insertions inside a name versus insertions at its boundaries.
- Unicode punctuation, case folding and spans containing no normalized words.
- Missing model when enabled and ordinary use without the model.
- Empty mention denominator and safely escaped example text.

## Task 1 — Detect and score mentions

- [ ] In tests/aspects/test_named_entity_presence.py, add failing cases for the first four review points. Assert “Alice called Acme Labs” versus “Alice called Acme” yields [True, False] for the supplied person and organization spans. Run the new tests and confirm failure.
- [ ] In src/mondegrin/aspects/base.py define NameMention(text: str, correct: bool) and optional Partition.name_mentions keyed by line. In src/mondegrin/aspects/named_entity_presence.py implement score_mentions(reference: str, prediction: str, spans: list[tuple[int, int]]) -> list[NameMention]. Map offsets to normalized tokens, then walk one traceback for the whole clip. Ignore empty spans and count only uninterrupted matches.
- [ ] Implement NamedEntityPresence.group(records) using one locally loaded pipeline per analysis and batched original references. Exclude non-PERSON/ORG labels. Assign every record once, including empty groups. Register the type in src/mondegrin/aspects/__init__.py. Provide an install hint for missing dependencies or model.
- [ ] Pin compatible optional spaCy and English model versions, verify resolution on the supported interpreter, and update pyproject.toml and uv.lock as needed. Run the focused tests and a real-model smoke test. Commit the tested tagging and scoring changes.

## Task 2 — Show scores in the report

- [ ] Add failing tests in tests/test_report.py for the count, denominator, unavailable rate, escaped mention text, and absence of mention details in unrelated tabs. Run the focused tests to confirm failure.
- [ ] Carry name_mentions through src/mondegrin/comparison.py into AspectResult. Compute total and correct counts from occurrence results. In src/mondegrin/templates/report.html and examples.html render the count and rate, plus each example’s detected text and match status. Preserve existing sampling and bootstrap behavior.
- [ ] Document installation, opt-in YAML, labels and denominator in README.md. Exercise the normal CLI with the installed model and inspect the resulting HTML for the group comparison and examples.
- [ ] Run the full suite with uv run python -m pytest (or the repository’s documented test runner) and run the configured lint checks. Commit the report and documentation changes.
