const results = document.getElementById("results");
const pageSize = 25;

function centerError(pair, behavior = "instant") {
  const line = pair.parentElement;
  const space = Math.max(0, line.clientWidth - pair.offsetWidth);
  line.scrollTo({left: pair.offsetLeft - space / 2, behavior});
}

function alignment(edits) {
  const line = element("div", null, "alignment");
  line.tabIndex = 0;
  line.setAttribute("role", "group");
  line.setAttribute("aria-label", "Reference above prediction. Scroll horizontally.");
  const errors = [];
  for (let i = 0; i < edits.length;) {
    const [ref, hyp] = edits[i];
    if (ref === hyp) {
      const pair = element("span", null, "pair");
      pair.append(element("span", ref), element("span", hyp));
      line.append(pair);
      i++;
      continue;
    }

    // Navigate a run of adjacent edits as one phrase, without changing WER.
    const pair = element("button", null, "pair error");
    const sides = [element("span"), element("span")];
    while (i < edits.length && edits[i][0] !== edits[i][1]) {
      const words = edits[i++];
      const change = words[0] === null ? "Insertion" : words[1] === null ? "Deletion" : "Substitution";
      words.forEach((word, side) => {
        if (word === null) return;
        const token = element("span", word);
        token.title = change;
        if (sides[side].hasChildNodes()) sides[side].append(" ");
        sides[side].append(token);
      });
    }
    for (const side of sides) if (!side.hasChildNodes()) side.textContent = "—";
    pair.append(...sides);
    pair.setAttribute("aria-label", "Reference: " + sides[0].textContent + ". Prediction: " + sides[1].textContent);
    line.append(pair);
    errors.push(pair);
  }

  const controls = element("div", null, "error-nav");
  const previous = element("button", "‹ Previous error");
  const next = element("button", "Next error ›");
  const count = element("span");
  count.setAttribute("role", "status");
  controls.append(previous, count, next);
  let current = 0;
  function select(index) {
    errors[current].removeAttribute("aria-current");
    current = (index + errors.length) % errors.length;
    errors[current].setAttribute("aria-current", "true");
    count.textContent = (current + 1) + " of " + errors.length;
    if (line.isConnected) centerError(errors[current], "auto");
  }
  errors.forEach((pair, index) => { pair.onclick = () => select(index); });
  previous.onclick = () => select(current - 1);
  next.onclick = () => select(current + 1);
  previous.disabled = next.disabled = errors.length === 1;
  select(0);
  return [line, controls];
}

function centerVisibleErrors() {
  for (const pair of results.querySelectorAll('.recordings .error[aria-current="true"]')) {
    centerError(pair);
  }
}
window.addEventListener("resize", centerVisibleErrors);

function clock(seconds) {
  return Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
}

function player({url, waveform}) {
  const media = document.getElementById("player").content.firstElementChild.cloneNode(true);
  const play = media.querySelector("button");
  const audio = media.querySelector("audio");
  const seek = media.querySelector("input");
  const time = media.querySelector("time");
  const name = media.querySelector(".filename");
  const file = decodeURIComponent(url);
  name.textContent = file.split("/").pop();
  name.title = file;
  seek.setAttribute("aria-label", "Seek " + file);
  const bars = media.querySelector(".bars");
  if (waveform) {
    const peaks = waveform.peaks;
    bars.setAttribute("viewBox", "0 0 " + peaks.length * 4 + " 38");
    bars.querySelector("path").setAttribute("d", peaks.map((peak, i) =>
      "M" + (4 * i + 2) + " " + (18 - peak) + "v" + (2 + 2 * peak)
    ).join(""));
  }
  const played = bars.cloneNode(true);
  played.classList.add("played");
  bars.after(played);

  let duration = waveform?.duration ?? 0;
  let frame;
  function progress(position) {
    seek.value = position;
    seek.setAttribute("aria-valuetext", position.toFixed(1) + " seconds");
    time.textContent = clock(position) + " / " + (duration ? clock(duration) : "–:––");
    media.style.setProperty("--progress", (duration ? position / duration * 100 : 0) + "%");
  }
  function tick() {
    progress(audio.currentTime);
    if (!audio.paused && audio.isConnected) frame = requestAnimationFrame(tick);
  }
  function sync() {
    cancelAnimationFrame(frame);
    play.setAttribute("aria-label", (audio.paused ? "Play " : "Pause ") + file);
    play.classList.toggle("playing", !audio.paused);
    seek.disabled = !duration;
    seek.max = duration;
    tick();
  }
  audio.onloadedmetadata = () => {
    duration = audio.duration;
    sync();
  };
  audio.onplay = audio.onpause = audio.onended = sync;
  seek.oninput = () => {
    if (audio.readyState) audio.currentTime = seek.valueAsNumber;
    progress(seek.valueAsNumber);
  };
  play.onclick = () => {
    if (!audio.paused) {
      audio.pause();
      return;
    }
    for (const other of results.querySelectorAll("audio")) {
      if (other !== audio) other.pause();
    }
    media.querySelector(".problem")?.remove();
    if (!audio.src || audio.error) {
      audio.src = url;
      audio.currentTime = seek.valueAsNumber;
    }
    audio.play().catch(error => {
      if (!audio.isConnected || error.name === "AbortError") return;
      sync();
      const problem = element("span", "Audio unavailable. Check the file at " + file, "problem");
      problem.setAttribute("role", "alert");
      media.append(problem);
    });
  };
  sync();
  return media;
}

function recording({line, clip}) {
  const article = element("article");
  article.dataset.line = line;
  const original = element("details");
  original.append(element("summary", "Original transcripts"),
    element("p", "Reference: " + clip.reference), element("p", "Prediction: " + clip.prediction));
  const content = element("div", null, "transcript");
  content.append(...alignment(clip.edits), original);
  article.append(player(clip), content);
  return article;
}

// Only animate rows visible in both the inspector and the browser viewport.
function visibleRecordings() {
  const top = results.querySelector(".toolbar").getBoundingClientRect().bottom;
  const bottom = Math.min(innerHeight, results.getBoundingClientRect().bottom);
  const visible = new Map();
  for (const item of results.querySelectorAll(".recordings > article, :scope > p")) {
    const rect = item.getBoundingClientRect();
    if (rect.bottom > Math.max(0, top) && rect.top < bottom) {
      visible.set(item.dataset.line ?? item.textContent, {
        item, y: rect.top, opacity: getComputedStyle(item).opacity
      });
    }
  }
  return visible;
}

function filterRecordings(rows, matches, matchedCount) {
  if (!results.childElementCount || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    showResults(rows, matches, matchedCount);
    return;
  }
  const before = visibleRecordings();
  showResults(rows, matches, matchedCount);
  const after = visibleRecordings();

  for (const [key, {item, y}] of after) {
    const previous = before.get(key);
    if (previous) {
      const offset = previous.y - y;
      if (!offset && previous.opacity === "1") continue;
      item.animate([
        {transform: "translateY(" + offset + "px)", opacity: previous.opacity},
        {transform: "translateY(0)", opacity: 1}
      ], {duration: 350, easing: "cubic-bezier(.2,.7,.25,1)"});
    } else {
      item.animate([{opacity: 0}, {opacity: 1}], {duration: 230, delay: 155, fill: "backwards"});
    }
  }

  // Keep departing rows out of layout, keyboard navigation and the next update.
  const leaving = element("div", null, "leaving");
  leaving.inert = true;
  const origin = results.getBoundingClientRect().top + results.clientTop;
  for (const [key, {item, y, opacity}] of before) {
    if (after.has(key) || opacity === "0") continue;
    for (const animation of item.getAnimations()) animation.cancel();
    item.style.top = (y - origin) + "px";
    item.style.opacity = opacity;
    leaving.append(item);
  }
  if (leaving.childElementCount) {
    results.append(leaving);
    leaving.animate([{opacity: 1}, {opacity: 0}], 155).onfinish = () => leaving.remove();
  }
}

function showResults(rows, matches, matchedCount) {
  for (const audio of results.querySelectorAll("audio")) audio.pause();
  const header = element("div", null, "toolbar");
  const title = element("h2", "Recordings with errors");
  header.append(title, element("span", matches.length.toLocaleString("en-US"), "badge"));
  const back = element("a", "Back to filters", "jump");
  back.href = "#filters";
  header.append(back);
  results.replaceChildren(header);
  results.scrollTop = 0;
  if (!matches.length) {
    const message = !rows.length ? "No recordings to analyze. Check the reference text."
      : !matchedCount ? "No matching recordings. Deselect a cell or reset filters."
      : "No errors in these recordings.";
    results.append(element("p", message));
    return;
  }
  const pages = element("div", null, "pages");
  let start = 0;
  function pageList() {
    const list = element("div", null, "recordings");
    for (const index of matches.slice(start, start + pageSize)) list.append(recording(rows[index]));
    return list;
  }
  pages.append(pageList());
  if (matches.length > pageSize) {
    const pager = element("div", null, "pager");
    const previous = element("button", "Previous");
    const next = element("button", "Next");
    const range = element("span");
    range.setAttribute("role", "status");
    range.style.minWidth = (2 * String(matches.length).length + 1) + "ch";
    function updatePager() {
      const end = Math.min(start + pageSize, matches.length);
      range.textContent = (start + 1) + "–" + end;
      previous.disabled = start === 0;
      next.disabled = end === matches.length;
    }
    function turn(direction) {
      // Settle an interrupted push before starting the next one.
      pages.querySelector(".outgoing")?.remove();
      const old = pages.querySelector(".recordings");
      for (const animation of old.getAnimations({subtree: true})) animation.cancel();
      for (const audio of old.querySelectorAll("audio")) audio.pause();
      const offset = header.getBoundingClientRect().bottom - pages.getBoundingClientRect().top;
      start += direction * pageSize;
      updatePager();
      const list = pageList();
      old.inert = true;
      old.className = "outgoing";
      old.style.top = -offset + "px";
      pages.append(list);
      results.scrollTop = 0;
      if (results.getBoundingClientRect().top < 0) results.scrollIntoView({block: "start"});
      centerVisibleErrors();

      if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
        old.remove();
        return;
      }
      const timing = {duration: 350, easing: "cubic-bezier(.25,.7,.25,1)"};
      const slide = x => ({transform: "translateX(" + x + "%)"});
      old.animate([slide(0), slide(-100 * direction)], timing).onfinish = () => old.remove();
      list.animate([slide(100 * direction), slide(0)], timing);
    }
    previous.onclick = () => turn(-1);
    next.onclick = () => turn(1);
    updatePager();
    pager.append(previous, range, next);
    header.append(pager);
  }
  results.append(pages);
  centerVisibleErrors();
}
