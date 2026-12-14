Work in progress

Each aspect accepts an optional `title` in YAML to override its dashboard heading.
Use distinct titles when listing the same aspect type more than once.

```yaml
aspects:
  - type: audio_length
    title: Duration
```

Consecutive named-entity aspects share a “Named entities” heading and the
“Detected” and “Not detected” columns. Give each row a title that describes
its tags. Each row filters recordings independently.

```yaml
aspects:
  - type: named_entity_presence
    title: Numericals
    tags: [CARDINAL, ORDINAL, MONEY, PERCENT, QUANTITY, DATE, TIME]
  - type: named_entity_presence
    title: Names and organizations
    tags: [PERSON, ORG]
```

**Overlapping speech** uses fixed percentages of each recording’s full duration, including silence. A 10-second clip with 2.5 seconds of simultaneous speech falls in the 20–30% band. Each band includes its upper limit, and the first includes zero. Unlike speech quality, `overlapping_speech_ratio` does not accept `quantiles`.
