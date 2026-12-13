const {rows, aspects} = JSON.parse(document.getElementById("dataset").textContent);
const sizes = aspects.map(a => a.buckets.length);
const selected = aspects.map(() => new Set());
const baseline = aggregate(rows, sizes, selected);
const tooltip = document.getElementById("tooltip");
const chips = document.getElementById("chips");
const clear = document.getElementById("clear");
const selection = document.getElementById("selection");

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function rate(t) {
  return t.words ? (100 * wer(t)).toFixed(2) + "%" : "—";
}

function count(n) {
  return n.toLocaleString("en-US") + (n === 1 ? " recording" : " recordings");
}

function spanLabel(bucket) {
  if (!bucket.range) return bucket.label;
  const percent = q => Number((100 * q).toPrecision(12));
  return percent(bucket.range.q0) + "–" + percent(bucket.range.q1) + "%";
}

function interval(bucket) {
  const r = bucket.range;
  if (!r || r.low === null) return "";
  const scale = r.unit === "fraction" ? 100 : 1;
  const unit = r.unit === "fraction" ? "%" : " " + r.unit;
  const show = n => Number((n * scale).toPrecision(5));
  const exact = show(r.low) === show(r.high) && r.low !== r.high;
  const bounds = [r.low, r.high].map(n => exact ? n * scale : show(n));
  return "\n" + (r.q0 === 0 ? "[" : "(") + bounds.join(", ") + "]" + unit;
}

function inspect(cell) {
  tooltip.textContent = cell.getAttribute("aria-label");
  tooltip.hidden = false;
  const rect = cell.getBoundingClientRect();
  const x = rect.left + (rect.width - tooltip.offsetWidth) / 2;
  tooltip.style.left = Math.max(6, Math.min(x, innerWidth - tooltip.offsetWidth - 6)) + "px";
  const y = rect.top - tooltip.offsetHeight - 8;
  tooltip.style.top = (y < 6 ? rect.bottom + 8 : y) + "px";
}

function hideTooltip() { tooltip.hidden = true; }
window.addEventListener("scroll", hideTooltip, true);
window.addEventListener("resize", hideTooltip);
document.addEventListener("keydown", event => { if (event.key === "Escape") hideTooltip(); });
document.addEventListener("pointerdown", hideTooltip);

function toggle(axis, bin) {
  const filter = selected[axis];
  if (!filter.delete(bin)) filter.add(bin);
  refresh();
}

const matrix = document.getElementById("plots");
let previousLabels = [];

function makePlot(aspect, axis) {
  const labels = aspect.buckets.map(spanLabel);
  // Only share a header when the actual quantile boundaries or categories match.
  const columns = String(labels.length);
  if (labels.length !== previousLabels.length || labels.some((label, i) => label !== previousLabels[i])) {
    const headings = element("div", null, "headings");
    headings.style.setProperty("--columns", columns);
    headings.append(element("span", "WER and clips", "row-title"));
    for (const label of labels) headings.append(element("span", label));
    matrix.append(headings);
    previousLabels = labels;
  }
  const plot = element("section", null, "plot");
  plot.style.setProperty("--columns", columns);
  const title = element("div", null, "row-title");
  title.append(element("h2", aspect.title));
  if (aspect.ends.length) title.append(element("small", aspect.ends.join(" → ")));
  plot.append(title);
  matrix.append(plot);

  return aspect.buckets.map((bucket, bin) => {
    const cell = element("button", null, "bucket");
    cell.dataset.axis = axis;
    cell.dataset.bin = bin;
    const all = baseline.plots[axis][bin];
    cell.setAttribute("aria-disabled", !all.count);
    const value = element("span", null, "value");
    const size = element("span", null, "size");
    cell.append(value, size);
    cell.onfocus = cell.onpointerenter = () => inspect(cell);
    cell.onblur = cell.onpointerleave = hideTooltip;
    cell.onclick = () => {
      if (all.count) toggle(axis, bin);
      inspect(cell);
    };
    plot.append(cell);
    const description = aspect.title + " " + labels[bin] + interval(bucket)
      + "\nAll    " + rate(all) + "   " + count(all.count);
    return {cell, value, size, description};
  });
}

const plots = aspects.map(makePlot);

// Keep the same color for the same WER across filters. Only the color saturates.
function heatColor(fraction) {
  if (fraction === null) return "var(--mist)";
  const position = Math.min(4, fraction / 0.075);
  const stop = Math.min(3, Math.floor(position));
  return `color-mix(in srgb, var(--heat-${stop}) ${(1 - position + stop) * 100}%, var(--heat-${stop + 1}))`;
}

function drawPlots(filtered) {
  plots.forEach((cells, axis) => {
    cells.forEach(({cell, value, size, description}, bin) => {
      const current = filtered.plots[axis][bin];
      const active = selected[axis].has(bin);
      cell.setAttribute("aria-pressed", active);
      cell.setAttribute("aria-label", description + "\nFiltered    " + (current.count
        ? rate(current) + "   " + count(current.count)
        : "No matching recordings"));
      cell.style.backgroundColor = heatColor(wer(current));
      value.textContent = current.count ? (100 * wer(current)).toFixed(1) + "%" : "—";
      size.textContent = current.count.toLocaleString("en-US");
      if (active) {
        const label = aspects[axis].title + " " + spanLabel(aspects[axis].buckets[bin]);
        const chip = element("button", label + " ×");
        chip.setAttribute("aria-label", "Remove " + label);
        chip.onclick = () => { toggle(axis, bin); cell.focus(); };
        chips.append(chip);
      }
    });
  });
}

function refresh() {
  hideTooltip();
  chips.replaceChildren();
  const active = selected.some(s => s.size);
  const result = active ? aggregate(rows, sizes, selected) : baseline;
  clear.hidden = !active;
  selection.textContent = active
    ? count(result.total.count) + " · WER " + rate(result.total)
    : "Select cells to filter recordings";
  drawPlots(result);
  showResults(rows, result.errors, result.total.count, 0);
}

clear.onclick = () => {
  selected.forEach(s => s.clear());
  refresh();
  document.querySelector('.bucket[aria-disabled="false"]')?.focus();
};
document.getElementById("overall").textContent = rate(baseline.total);
document.getElementById("count").textContent = count(rows.length);
refresh();
