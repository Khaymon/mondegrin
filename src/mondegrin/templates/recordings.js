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

function recording({line, clip}) {
  const article = element("article");
  article.dataset.line = line;
  const media = element("div", null, "media");
  const file = decodeURIComponent(clip.url);
  const play = element("button", "▶", "play");
  play.setAttribute("aria-label", "Play " + file);
  const name = element("span", file.split("/").pop());
  name.title = file;
  const audio = element("audio");
  audio.preload = "none";
  audio.setAttribute("aria-label", file);
  audio.onplay = () => {
    for (const other of results.querySelectorAll("audio")) {
      if (other !== audio) other.pause();
    }
  };
  play.onclick = () => {
    media.querySelector(".problem")?.remove();
    audio.controls = true;
    audio.src = clip.url;
    play.hidden = true;
    audio.focus();
    audio.play().catch(error => {
      if (!audio.isConnected || error.name === "AbortError") return;
      audio.controls = false;
      play.hidden = false;
      const problem = element("span", "Audio unavailable. Check the file at " + file, "problem");
      problem.setAttribute("role", "alert");
      media.append(problem);
    });
  };
  media.append(play, name, audio);
  const original = element("details");
  original.append(element("summary", "Original transcripts"),
    element("p", "Reference: " + clip.reference), element("p", "Prediction: " + clip.prediction));
  const content = element("div", null, "transcript");
  content.append(alignment(clip.edits), original);
  article.append(media, content);
  return article;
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
      : !matchedCount ? "No matching recordings. Remove a filter or clear all."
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
