# WER Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the narrative ASR report with eight linked plots and a paginated, playable error list for the current configuration.

**Architecture:** Python fixes bucket membership and embeds one dataset in the generated HTML. A pure JavaScript reducer computes pooled WER and matching indices. The DOM layer owns selection, rendering and playback.

**Tech Stack:** Python ≥3.13, uv, Pydantic, Jinja, inline CSS and JavaScript. Node 22 built-in tests and Playwright Chromium are development tools only.

**Spec:** [Approved dashboard design](../specs/2026-12-13-wer-dashboard-design.md). Read both before execution.

## Global Constraints

- Preserve the CLI invocation, atomic output, record preparation, inference, caching and normalization.
- One local HTML file, relative audio on demand, no server, external runtime dependencies, network or build step.
- Nine default cuts from 0.1 through 0.9, fixed per corpus. Respect custom quantiles and categorical aspects.
- OR within a plot, AND across plots. Every plot ignores only its own filter. Every total includes perfect matches.
- No statistical testing, significance findings, sampled examples, old report mode or compatibility aliases.
- Follow the spec's English copy, palette, typography, keyboard support and responsive layout. Keep the README in Russian.

## Review Focus

1. Repeated cutoffs leave visible empty slots without splitting equal measurements (Task 2).
2. A recording failing two filters must contribute to no filtered plot (Task 1).
3. Literal closing script tags and reserved URL characters must survive export safely (Task 2).
4. High insertion counts can exceed 100% WER without clipping (Task 3).
5. Changing filters on page two must stop playback and restore page one even when the new intersection is empty (Task 4).

---

## File map and shared contract

Paths below use `src/mondegrin/` as the base for package files. Tasks 1–2 establish independent calculation and export contracts. Task 3 switches the CLI and templates together. Task 4 completes inspection and verifies the generated artifact. Stage only each task's named changes.

The embedded JSON object has `name: str`, `excluded: int`, `aspects: AspectView[]` and `rows: Row[]`. Array positions are stable IDs, including empty buckets.

- `AspectView = {title: string, ends: string[], buckets: Bucket[]}`. Each bucket has `label: string` and `range: null | {q0:number,q1:number,low:number|null,high:number|null,unit:string}`. First lower bound inclusive, subsequent ones exclusive, all upper bounds inclusive. Categories use null ranges and their actual labels.
- `Row = {line:number,words:number,errors:number,ids:number[],clip:Clip|null}`. One ID per configured aspect in order. Only errors have a clip.
- `Clip = {url:string,reference:string,prediction:string,edits:[string|null,string|null][]}`. Use the decoded relative URL as file identity.
- `Totals = {count:number,words:number,errors:number}`. WER is a fraction internally and a percentage only in the UI.

### Task 1: Filter arithmetic

**Files:** Create `templates/filter.js`, `tests/filter.test.cjs`. Modify `.github/workflows/tests.yml` to run the Node test.

**Interfaces:** `aggregate(rows: Row[], sizes: number[], selected: Set<number>[]): {total: Totals, plots: Totals[][], errors: number[]}` returns ordered row indices in errors. `wer(t: Totals): number|null`. Use plain functions in the inline script, loaded with Node's vm in the unit test.

- [ ] **1.** Add `test('pooled rates and self-excluding filters')`. Fixture tuples are (words, errors, ids). Use (1,2,[0,0,0]), (3,0,[0,0,1]), (2,1,[1,0,0]), (4,1,[0,1,1]), (1,1,[1,1,0]). Use sizes [3,2,2]. Assert the following with strict Node assertions.

```js
assert.equal(wer(all.total), 5/11)
assert.equal(wer(all.plots[0][2]), null)
assert.equal(wer(all.plots[1][0]), 3/6)
// First two axes each select 0, third is unrestricted.
assert.deepEqual(Array.from(filtered.errors), [0])
assert.equal(wer(filtered.total), 2/4)
assert.equal(wer(filtered.plots[0][1]), 1/2)
assert.equal(wer(filtered.plots[1][1]), 1/4)
assert.equal(wer(filtered.plots[2][1]), 0)
assert.equal(filtered.plots[2][0].count, 1)
```

- [ ] **2.** Add `test('multi-select, reset and no matches')`. Selecting {0,1} on axis one and {0} on axis two gives indices [0,2]. Selecting {1},{1},{1} gives zero matches. Empty sets restore [0,2,3,4]. Empty input yields null WER.
- [ ] **3.** Run `node --test tests/filter.test.cjs`. Expect missing filter script.
- [ ] **4.** Implement the two functions. Count failed filters and remember the last failed axis per row. Zero failures update totals and every plot, one updates only that axis, two or more skip the row. Allocate all bins before scanning.
- [ ] **5.** Add Node 22 setup and the same test command to CI. Rerun locally and expect both tests to pass.
- [ ] **6.** Commit as `Compute pooled WER for linked plot selections`.

### Task 2: Structured partitions and export

**Files:** Modify `aspects/{base,quantile,background_noise,lexical_rarity,overlapping_speech_ratio,reference_length,audio_length,words_per_second,non_speech_ratio,named_entity_presence}.py`, `tests/helpers.py`, `tests/aspects/test_{aspects,audio_length,lexical_rarity,overlapping_speech_ratio}.py`, `tests/test_report.py`. Create `dashboard.py`, `tests/test_dashboard.py`. Update the outgoing template's rule reference in `templates/report.html` with its corresponding obsolete assertions.

**Interfaces:** Keep `Partition.groups: dict[str,list[Record]]` and membership validation. Replace rule with ordered `ranges: list[BucketRange] | None` matching group order, validating equal lengths. Define `BucketRange` in base.py with the shared range fields. Quantitative classes own units and endpoint captions. `dashboard.build_data(name: str, records: list[Record], partitions: list[tuple[Aspect, Partition]], excluded: int, output: Path) -> dict` produces the shared JSON shape.

- [ ] **1.** In test_audio_length.py check the 0.75 upper bound equals 2.0 seconds. Replace reference-length rule assertions with `test_decile_ranges`. For lengths 1 through 10 assert ten buckets, first bounds (1,1), last (9,10), unit words. For ten equal lengths assert counts [10,0,0,0,0,0,0,0,0,0]. Empty data has ten unknown intervals. Keep invalid cuts, 0.14 nearest rank, 0.9999999 precision, missing/duplicate membership and explicit quantile tests. Pin explicit cuts in fixtures testing a particular grouping. Verify all numeric classes inherit deciles and named entities keep their two labels.
- [ ] **2.** Add `test_export` with 27 errors and one correct recording across two aspects, nonconsecutive line numbers, an output subdirectory and a file named `a #?%ю.wav`. Check the following.

```python
self.assertEqual([r["line"] for r in data["rows"]], [r.line for r in records])
self.assertEqual(sum(r["clip"] is not None for r in data["rows"]), 27)
self.assertTrue(all(len(r["ids"]) == 2 for r in data["rows"]))
self.assertEqual(data["rows"][0]["clip"]["url"], "../a%20%23%3F%25%D1%8E.wav")
self.assertIsNone(data["rows"][-1]["clip"])
```

- [ ] **3.** Run `uv run --locked python -m unittest discover -s tests -v`. Expect missing export module and range failures.
- [ ] **4.** Use existing nearest ranks and bisect_left once per aspect. Store actual min, cutoffs and max. Centralize defaults as [i/10 for i in range(1,10)]. Drop DNSMOS label rewriting and per-aspect defaults. Use words, seconds, words/s, fractions displayed as percentages, BAK/SIG/OVRL scores and mean IDF. Higher BAK means cleaner. Categories have no numeric endpoints. Remove old rule producers and display.
- [ ] **5.** Build row IDs by dataset line from checked memberships. Call align with traceback once per erroneous recording. Use os.path.relpath from the output parent, POSIX separators and urllib.parse.quote with slash safe. Never read media for export. Remove obsolete descriptive class fields when unused.
- [ ] **6.** In `test_export_safe_json` round-trip a transcript containing `</script><img src=x>` through Jinja's tojson filter. Assert no literal closing tag in serialized data and exact recovered text. Repeat against actual HTML in Task 3.
- [ ] **7.** Repeat unittest discovery. Expect green including retained model tests. Commit as `Export fixed quantile ranges and one row per recording`.

### Task 3: Replace the statistical report with linked plots

**Files:** Modify `__init__.py`, `config.py`, `report.py`, `templates/report.html`, `templates/report.css`, `config.yaml`, `README.md`, `tests/test_report.py`, `tests/aspects/test_aspects.py`. Create `templates/dashboard.js`, `tests/browser/dashboard.py`. Delete `comparison.py`, `tests/test_comparison.py`, `templates/aspect-tabs.js`, `templates/examples.html`.

**Interfaces:** `report.render(data: dict) -> str` embeds Task 2 output in `script#dataset[type="application/json"]`. Include filter.js then dashboard.js inline. `refresh(): void` updates plots and summaries from Task 1. `#results` receives Task 4's list. Use `button[data-axis][data-bin]` and aria-pressed for every bucket.

- [ ] **1.** Migrate CLI tests to parse the JSON element. Verify 36 rows, 12 clips, 54 words and 12 errors in ReportTests' default dataset. Preserve mocked inference reuse, named tags, custom cuts, exclusions, empty corpus and output validation. Assert no base64 audio, statistical copy or injected image, and parse the literal script-closing transcript back unchanged. Reject even `min_group_size: 10` and verify bundled YAML has eight ten-bin plots.
- [ ] **2.** Create an opt-in Python Playwright check using a temporary local HTML fixture from build_data and render. Use Task 1's assignments with three categorical test aspects and consistent aligned records, including a one-word reference with two insertions. Test offline Chromium at 1440×900. Assert seven buttons, the empty third bin disabled, baseline 45.45%, and after selecting the first two axes' first bins, 50.00% across two matches. Check keyboard toggles, retained focus, chips, clear, tooltip values, zero versus absent, and max scale at least 200% when filtering axis three to bin zero and axis two to bin zero shows axis one's first bucket at 200%.
- [ ] **3.** Run unittest discovery and `uv run --locked --with playwright python tests/browser/dashboard.py` after `uv run --locked --with playwright playwright install chromium`. Expect old report assertions and missing dashboard elements to fail. Use the installed package via uv, no production dependency.
- [ ] **4.** Remove comparison and minimum-size settings, update CLI help, retain validation before rendering and atomic writes. Remove bundled cuts. Inline escaped JSON and scripts via Jinja. Replace the old template, CSS and scripts together. Document removal of min_group_size, default deciles, explicit cuts, browser requirements and relative paths.
- [ ] **5.** Compute baseline once. Create controls once and update heights, shared scale, counts, accessible labels and selection states in place. Use spec colors and type, aligned four/two/one-column grid, shared legend, dataset details and outline selection. Show bucket boundaries, units, both counts and rates on hover, focus and touch. Provide removable chips and clear all. Never disable a baseline-populated bucket for a filtered zero. Keep stable focus after chip removal.
- [ ] **6.** Rerun both checks expecting green. Commit as `Replace bootstrap comparisons with an offline linked WER overview`.

### Task 4: Error inspection and release checks

**Files:** Create `templates/recordings.js`. Modify `templates/{report.html,report.css,dashboard.js}`, `tests/browser/dashboard.py`, `README.md`.

**Interfaces:** `showResults(rows: Row[], matches: number[], matchedCount: number, page: number): void` renders into #results. Pass aggregate.errors, aggregate.total.count and zero-based page. Filter changes call with page zero. Page controls reuse the current matches.

- [ ] **1.** Extend browser checks with 27 errors and a correct row, a valid local WAV, a missing path and a literal HTML-looking transcript. Assert 25 entries then two, input order, no media source before play, successful first playback, recoverable missing audio, original text, aligned edit labels and no executable markup. Start playback on page two, filter to an empty intersection, verify paused audio and clear to page one. Verify perfect-only and empty corpus messages separately.
- [ ] **2.** Run the Task 3 browser command. Expect missing result controls.
- [ ] **3.** Implement the paginated results using textContent and paired edit cells. Label gaps, substitutions, insertions and deletions. Expand original text on request. Set native audio source only on user action. Stop previous playback on replacement. Preserve transcript access on media errors. Add the script before dashboard initialization and document controls.
- [ ] **4.** Build the eight-aspect fixture from ten synthetic rows with numeric ranges and repeat it with 100 bins for local scrolling. Check desktop 1440px, tablet 900px and phone 390px at reduced motion with screenshots. Assert 4/2/1 columns on the eight-aspect fixture, no page overflow, legible long alignments, reachable dense cuts, keyboard activation and tap selection. Rerun browser checks and expect all assertions to pass.
- [ ] **5.** Run the following in the repository. Expect all tests, formatting and static checks clean. Generate to a separate file beside the old report to keep its reference numbers intact.

```sh
uv run --locked python -m unittest discover -s tests -v
node --test tests/filter.test.cjs
uv run --locked --only-group lint ruff check src tests
uv run --locked --only-group lint ruff format --check src tests
uv run --locked --only-group lint vulture
uv run --locked mondegrin data/dataset.jsonl --config config.yaml -o dashboard.html
wc -c dashboard.html
```

- [ ] **6.** Add an optional HTML path to the browser check. Run `uv run --locked --with playwright python tests/browser/dashboard.py dashboard.html`. Check 80 bucket positions and compare totals against report.html for unchanged data (19,870 records, 50,708 errors, 404,103 words, 12.55%). Measure navigation to first rendered results and median/p95 click-to-next-paint time across 30 toggles using two animation frames. Record size, timings and test environment in the execution summary. Investigate discrepancies without silently changing reference values.
- [ ] **7.** Commit as `Inspect all matching transcription errors with local playback`. Leave generated reports and screenshots out of git.
