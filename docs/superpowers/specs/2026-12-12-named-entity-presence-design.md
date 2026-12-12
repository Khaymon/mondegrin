# English named-entity presence

Compare corpus WER between recordings with and without detected person or organization names. Report how often the prediction preserves a detected reference name in full. Readers can use the examples to inspect both recognition errors and tagging errors.

## Approaches

The user chose automatic tagging for English references. This works with existing manifests and can discover previously unseen names. A glossary would provide control over the vocabulary but require maintenance and contextual disambiguation. Human-labeled mention spans would give a stronger benchmark but require additional dataset preparation.

## Proposed behavior

Enable the aspect with `type: named_entity_presence`. Use a local English tagger. The proposed default is spaCy’s en_core_web_sm. Pin a compatible model version, document its installation, and load it once when the aspect is enabled. If it is unavailable, give an actionable setup error. Tag the original reference text before WER normalization and retain PERSON and ORG spans. Label the groups “Detected name” and “No detected name.” Use the existing group WER and comparison rules.

Report correct mentions, total detected mentions, and their ratio across recordings. Each mention occurrence counts once. Map character spans to the existing normalized reference words and use the existing deterministic word alignment. A correct mention requires an uninterrupted run of matching words covering the full mention. Edits immediately outside that run do not affect it. Ignore spans with no normalized words. Display an unavailable rate when the denominator is zero. Show detected reference mentions and their match status in the recording examples so errors can be checked against the text.

For example, “Alice called Acme Labs” predicted as “Alice called Acme” scores one of two if the tagger finds Alice and Acme Labs. Missed tags fall outside the denominator. The score therefore measures preservation of automatically detected mentions. It does not measure tagger accuracy or penalize invented names except through ordinary WER.
