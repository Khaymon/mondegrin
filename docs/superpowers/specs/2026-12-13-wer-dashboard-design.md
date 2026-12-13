# Interactive WER dashboard

## Intent

Help someone reviewing speech recognition find where word error rate (WER) rises, combine conditions and hear the mistakes. The first screen should answer “where?” through plots. Aligned words and audio answer “what happened?” underneath. Keep dataset preparation, model inference, normalization and caching unchanged.

## Approaches

The user chose the overview after comparing both mockups. A four-column grid puts the eight current aspects in two rows on desktop and leaves the full width for transcripts. A split inspector kept recordings in view while filtering but made comparison across eight plots require more scrolling.

The user chose dynamic plots with a faint full-corpus reference. Static plots would be simpler but would hide interactions between conditions. The user chose relative audio links for access to every error without duplicating the audio dataset. Embedded samples omit errors and a copied media directory increases storage. Moving the HTML alone can break playback.

The user chose to remove statistical testing. Tests on the original corpus would describe a different population after filtering. Remove bootstrap calculations, confidence intervals, significance findings and their configuration. The report is exploratory. Do not rank findings, infer significance or retain a second report mode.

## Overview

The following is the proposed desktop arrangement in current configuration order.

```text
Mondegrin    dataset.jsonl                 Overall WER    Recordings
Word error rate by bucket                  All   Filtered   Selected
[Duration 0–20% ×] [Speech rate 70–100% ×]              Clear all

Reference length   Audio duration   Speech rate       Non-speech ratio
▇▆▄▃▃▂▂▂▃▃         ▇▅▄▃▂▂▂▃▃▄       ▅▄▃▂▂▂▃▄▅▆        ▃▃▂▂▂▃▃▄▅▆
Background noise   Speech quality   Overall quality   Lexical rarity
▇▆▅▄▃▃▂▂▂▂         ▇▆▄▃▂▂▂▂▁▁       ▇▅▄▃▃▂▂▂▁▁        ▂▂▂▂▃▃▄▅▆▇

Recordings with errors (count)                     Previous   Next
▶   Reference    Yes, let's do      Prediction    Yes, let's do [it]
```

Keep the overall WER and corpus size fixed. During filtering show matching recording count and pooled WER beside the filters. Show excluded empty references in dataset details. Use concise English labels. Avoid summary paragraphs, aspect tabs, repeated metric tables and decorative statistic cards. The distinguishing visual is the repeated set of selectable bars with a common baseline, followed by aligned speech errors.

My visual defaults follow the preview. Use white plotting surfaces, mist #F3F7FA, ink #142F46, baseline #C9D5E3, filtered blue #4666CF, selection teal #008672 and edit highlight #FFE3D9. Use Segoe UI with system sans-serif fallbacks and tabular digits, 23px section headings, 16px chart titles, 15px transcripts and 13px secondary labels. Left align titles and words. Align axes across charts. Use one continuous grid with subtle separators. Reflow to two columns then one and stack transcript pairs on phones. Allow local scrolling for dense buckets or long alignments. Keep visible keyboard focus, sufficient contrast, non-color cues, and respect reduced motion.

## Interaction and arithmetic

- Every configured aspect gets a plot. Quantitative aspects default to nine cut points from 0.1 through 0.9. Explicit YAML quantile lists still control resolution at generation time. Preserve nearest-rank thresholds, ties in the lower bucket and empty positions. Never rebucket on selection. Show actual measured boundaries with units and inclusivity on hover, focus or tap. Use meaningful direction labels, including noisier to cleaner for increasing background quality. Named-entity presence uses detected and absent categories with the configured tags, without artificial percentiles. Omit the separate mention accuracy summary.
- Use a shared zero-based WER scale across plots, covering both series including values above 100%. Label the scale. Show full data behind narrower filtered bars. Mark selected columns with an outline and fill. Distinguish zero WER from no observations. Display bucket span, measured interval or category, recording count and WER for both populations on inspection.
- Click, tap or press Enter or Space on a bucket to toggle it. Allow nonadjacent selections without modifiers. Show removable filters and Clear all. My proposal is click selection for the first version without drag brushing. Keep active selections removable even after their intersection empties. Disable only buckets empty in the original corpus.
- Use OR within each plot and AND between plots. For each plot, apply all filters except its own so alternative buckets remain comparable. Apply every filter to the matching totals and recording list. For example, selecting short duration and fast speech shows duration among fast recordings, speech rate among short recordings and every other plot for the intersection.
- Always divide total word errors by total normalized reference words, including perfect recordings. Never average recording percentages. Show an unavailable value for zero denominator. With no filters use the whole eligible corpus. Distinguish an empty corpus, an empty intersection and matches with no errors. Offer to clear filters when relevant.
- Show every matching recording with errors once, in dataset order, 25 per page by default. Reset pagination on filter changes. Provide file identity, on-demand audio, word-aligned reference and prediction with labeled substitutions, deletions and insertions, and expandable original text. Stop playback when leaving a result page. Missing audio leaves the transcript usable and explains how to restore the relative path.

## Implementation boundaries and migration

My proposed architecture keeps the existing Python CLI, Jinja templates and atomic HTML output. Open the file locally with inline CSS, plain JavaScript and embedded data. Require no network, server, CDN or build step. JavaScript is required for interaction. No upload, model execution or audio analysis in the browser.

1. Aspects own measurement and partitioning. Replace prose threshold rules with ordered structured bucket metadata and membership. Preserve the exactly-once membership check. Reuse measured cutoffs directly. Remove specialized default quantiles and redundant label rewrites. Keep validation for sorted distinct cut points in (0,1).
2. The CLI passes validated partitions, records, exclusions and output location to the renderer. Retire the comparison module and sampled example pipeline. Serialize one record per eligible input line with error and word counts and ordered bucket IDs. Include original texts, normalized alignment edits and audio location once per erroneous recording. Use URL-encoded relative paths from the final HTML parent and no embedded media. Safely serialize script data and render transcript content as text. Use native audio with preload disabled and assign the source on demand.
3. Browser code owns filter state and aggregation. Compute baseline once. On change, count failed aspect filters per record. Zero failures contribute everywhere, one failure contributes only to that aspect's chart, more contribute nowhere. Bound work by records times aspects plus bucket count. Render only the visible page of transcripts. Keep focus during updates. Data preparation and visualization must agree on bucket IDs.
4. Remove `min_group_size` from strict configuration and bundled YAML. Remove explicit bundled cuts to enable deciles for all eight current aspects. Existing users delete `min_group_size`, keep custom cuts if desired and regenerate with the same CLI. Update active docs, help, callers and tests. Retire obsolete statistical tests and assumptions about embedded media. Keep historical designs unchanged.

## Verification

Check defaults, custom cuts, ties, categories, empty data, invalid configuration and partition integrity in Python. Use hand-computed fixtures for pooled rates, perfect records, multiple selections, a third plot, no matches and reset. Verify all errors beyond ten are reachable once. Test safe text, encoded file paths from a different output directory and broken playback. Check the generated file offline in a browser with keyboard and touch-sized layouts, pagination and audio. Compare overall WER with the existing result on the same input. Measure generation size, initial load and selection latency on the roughly 20,000-record dataset before making speed claims. Run the project test and lint checks.

Exact internal data types, responsive breakpoints, chart drawing primitives and test harness are builder decisions. The preview's synthetic bar values and fixed example list are illustrative only.
