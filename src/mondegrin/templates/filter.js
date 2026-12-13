function wer(totals) {
  return totals.words ? totals.errors / totals.words : null;
}

function aggregate(rows, sizes, selected) {
  const empty = () => ({count: 0, words: 0, errors: 0});
  const total = empty();
  const plots = sizes.map(length => Array.from({length}, empty));
  const errors = [];

  function add(bucket, row) {
    bucket.count++;
    bucket.words += row.words;
    bucket.errors += row.errors;
  }

  rows.forEach((row, index) => {
    // Each plot ignores its own filter. A second miss excludes the row everywhere.
    let missed = -1;
    for (let axis = 0; axis < sizes.length; axis++) {
      const filter = selected[axis];
      if (filter.size && !filter.has(row.ids[axis])) {
        if (missed !== -1) return;
        missed = axis;
      }
    }
    if (missed !== -1) {
      add(plots[missed][row.ids[missed]], row);
      return;
    }
    add(total, row);
    if (row.errors) errors.push(index);
    for (let axis = 0; axis < sizes.length; axis++) {
      add(plots[axis][row.ids[axis]], row);
    }
  });
  return {total, plots, errors};
}
