# Inference failure ordering implementation plan

> **For agentic workers:** Use superpowers:executing-plans or superpowers:subagent-driven-development to implement the task below.

**Goal:** Simplify error propagation while reporting the earliest failing dataset line.

**Architecture:** Keep ordered collection in InferencePool.finish and format inference errors at the dataset boundary. Successful jobs can still be collected out of order.

**Tech stack:** Python, concurrent.futures, unittest.

**Spec:** [Inference failure ordering](../specs/2026-12-12-inference-failure-ordering-design.md)

## Global constraints

Preserve dataset and audio paths, line numbers, exception chaining, and bounded admission. Report the measured production line-count delta.

## Review focus

Check failures during queue admission and at end of input, competing worker failures, and malformed JSON following either a successful or failed inference.

## Task 1 — Simplify pool collection and loader diagnostics together

- [x] In tests/test_analysis_inference.py, exercise the existing event-controlled malformed-row scenario with an earlier successful model. Assert the error identifies the malformed row and chains its JSONDecodeError. Run the loader tests to establish baseline behavior.
- [x] In src/mondegrin/models/pool.py, simplify _collect(path) to consume one job. In submit(path, line), check for a published worker failure before collecting a completed job, so failures are resolved in input order.
- [x] In src/mondegrin/analysis.py, put a single InferenceError handler around iteration and final collection. Keep synchronous row errors line-specific and call finish(before_line=line) before raising them. Ensure the row handler cannot intercept worker failures as ordinary ValueErrors.
- [x] Run .venv/bin/python -m unittest discover -s tests and verify the full suite passes. Inspect git diff --stat and git diff --numstat -- src before committing the change.
