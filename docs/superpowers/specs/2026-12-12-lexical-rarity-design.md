# Lexical rarity

Compare WER across utterances by the average rarity of the words in their references. Estimate rarity locally from the dataset being analyzed.

## Approaches

The selected approach averages word rarity across the whole utterance. This gives greater weight to utterances where unusual vocabulary makes up a larger share of the text. Using only the rarest word produces large ties for words seen in one reference. Averaging the two rarest words would emphasize isolated names and terms in longer utterances.

## Measurement

Use the existing WER tokenizer and the same set of nonempty normalized references. Let N be the number of these references. For each word w, count the number of references df(w) containing it. Its rarity is ln(N / df(w)). The utterance score is the arithmetic mean of those values over word occurrences in its reference. Repeated words count once per reference in df and once per occurrence in the mean. Compute the corpus counts once per analysis. Predictions and audio have no role in the score.

For example, with references “a a b” and “a”, the word “a” scores zero and “b” scores ln(2). The utterances score ln(2)/3 and zero.

## Configuration and reporting

Proposed settings use the registered aspect name `lexical_rarity` and default quantiles `[0.8]`. Larger scores indicate rarer vocabulary. Use the existing quantile partition, WER comparisons and examples. The report rule explains mean IDF and shows the measured thresholds. Equal scores at the cutoff stay together in the lower group, so the upper group can be empty. An empty corpus uses the existing empty partition. Document that scores are relative to the reference corpus.
