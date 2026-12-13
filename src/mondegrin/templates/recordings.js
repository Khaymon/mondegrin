const results = document.getElementById("results");
const pageSize = 25;

function alignment(edits) {
  const box = element("div", null, "alignment");
  // Each pair wraps as a unit so edits stay aligned even in the narrow inspector.
  const key = element("div", null, "pair key");
  key.append(element("span", "Reference"), element("span", "Prediction"));
  box.append(key);
  for (const [ref, hyp] of edits) {
    const pair = element("div", null, "pair");
    const change = ref === null ? "Insertion" : hyp === null ? "Deletion" : "Substitution";
    for (const word of [ref, hyp]) {
      const token = element("span", word ?? "—");
      if (ref !== hyp) {
        token.title = change;
        token.className = word === null ? "gap" : "changed";
      }
      pair.append(token);
    }
    box.append(pair);
  }
  return box;
}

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
  content.append(alignment(clip.edits), original);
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
    showResults(rows, matches, matchedCount, 0);
    return;
  }
  const before = visibleRecordings();
  showResults(rows, matches, matchedCount, 0);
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

function showResults(rows, matches, matchedCount, page) {
  for (const audio of results.querySelectorAll("audio")) audio.pause();
  const start = page * pageSize;
  const end = Math.min(start + pageSize, matches.length);
  const header = element("div", null, "toolbar");
  const title = element("h2", "Recordings with errors");
  title.tabIndex = -1;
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
  if (matches.length > pageSize) {
    const pager = element("div", null, "pager");
    const go = (label, delta, disabled) => {
      const button = element("button", label);
      button.disabled = disabled;
      button.onclick = () => {
        showResults(rows, matches, matchedCount, page + delta);
        results.querySelector("h2").focus({preventScroll: true});
        results.scrollIntoView({block: "nearest"});
      };
      return button;
    };
    pager.append(go("Previous", -1, start === 0), element("span", (start + 1) + "–" + end),
      go("Next", 1, end === matches.length));
    header.append(pager);
  }
  const list = element("div", null, "recordings");
  for (const index of matches.slice(start, end)) list.append(recording(rows[index]));
  results.append(list);
}
