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

function inspect(bar) {
  tooltip.textContent = bar.getAttribute("aria-label");
  tooltip.hidden = false;
  const rect = bar.getBoundingClientRect();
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

function makePlot(aspect, axis) {
  const plot = element("section", null, "plot");
  const heading = element("h3", aspect.title);
  const scroll = element("div", null, "scroll");
  const graph = element("div", null, "graph");
  graph.style.minWidth = sizes[axis] * (sizes[axis] <= 10 ? 20 : 26) + "px";
  const ticks = ["ceiling", "middle", "zero"].map((name, i) => {
    const tick = element("span", null, "tick " + name);
    tick.style.top = i * 50 + "%";
    graph.append(tick);
    return tick;
  });
  const bars = aspect.buckets.map((bucket, bin) => {
    const bar = element("button", null, "bar");
    bar.dataset.axis = axis;
    bar.dataset.bin = bin;
    const empty = !baseline.plots[axis][bin].count;
    bar.setAttribute("aria-disabled", empty);
    bar.append(element("i"), element("i"));
    bar.onfocus = bar.onpointerenter = () => inspect(bar);
    bar.onblur = bar.onpointerleave = hideTooltip;
    bar.onclick = () => {
      if (!empty) toggle(axis, bin);
      inspect(bar);
    };
    graph.append(bar);
    return bar;
  });
  const captions = element("div", null, "axis");
  captions.style.minWidth = graph.style.minWidth;
  const labels = aspect.ends.length ? aspect.ends : aspect.buckets.map(b => b.label);
  for (const label of labels) captions.append(element("span", label));
  scroll.append(graph, captions);
  plot.append(heading, scroll);
  document.getElementById("plots").append(plot);
  return {bars, ticks};
}

const plots = aspects.map(makePlot);

function drawPlots(filtered) {
  const maximum = Math.max(...[baseline, filtered].flatMap(result =>
    result.plots.flat().map(t => wer(t) ?? 0)));
  const step = maximum > 1 ? 50 : maximum > 0.1 ? 5 : 1;
  const ceiling = Math.max(1, Math.ceil(maximum * 100 / step)) * step;
  plots.forEach(({bars, ticks}, axis) => {
    ticks.forEach((tick, i) => { tick.textContent = ceiling * (1 - i/2) + "%"; });
    bars.forEach((bar, bin) => {
      const bucket = aspects[axis].buckets[bin];
      const all = baseline.plots[axis][bin];
      const current = filtered.plots[axis][bin];
      const active = selected[axis].has(bin);
      bar.setAttribute("aria-pressed", active);
      bar.setAttribute("aria-label", aspects[axis].title + " " + spanLabel(bucket) + interval(bucket)
        + "\nAll       " + rate(all) + "   " + count(all.count)
        + "\nFiltered    " + rate(current) + "   " + count(current.count));
      bar.children[0].style.height = (wer(all) ?? 0) * 10000 / ceiling + "%";
      bar.children[1].style.height = (wer(current) ?? 0) * 10000 / ceiling + "%";
      if (!current.errors) bar.dataset.state = current.count ? "0" : "—";
      else delete bar.dataset.state;
      if (active) {
        const chip = element("button", aspects[axis].title + " " + spanLabel(bucket) + " ×");
        chip.onclick = () => { toggle(axis, bin); bar.focus(); };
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
    : "Select bars to filter recordings";
  drawPlots(result);
  showResults(rows, result.errors, result.total.count, 0);
}

clear.onclick = () => {
  selected.forEach(s => s.clear());
  refresh();
  document.querySelector('.bar[aria-disabled="false"]')?.focus();
};
document.getElementById("overall").textContent = rate(baseline.total);
document.getElementById("count").textContent = count(rows.length);
refresh();
