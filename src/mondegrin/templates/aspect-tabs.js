const panelTabs = new Map();

for (const tabList of document.querySelectorAll(".tabs")) {
  const tabs = Array.from(tabList.querySelectorAll("a"));
  const panels = tabs.map(tab => document.getElementById(tab.hash.slice(1)));

  function selectTab(active) {
    tabs.forEach((tab, i) => {
      const selected = tab === active;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      const panel = panels[i];
      if (!selected && !panel.hidden) {
        panel.querySelectorAll("audio").forEach(audio => audio.pause());
      }
      panel.hidden = !selected;
    });
  }

  tabList.setAttribute("role", "tablist");
  tabs.forEach((tab, i) => {
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-controls", panels[i].id);
    panels[i].setAttribute("role", "tabpanel");
    panels[i].setAttribute("aria-labelledby", tab.id);
    panels[i].tabIndex = 0;
    panelTabs.set(panels[i], () => selectTab(tab));
  });
  selectTab(tabs[0]);

  tabList.addEventListener("keydown", event => {
    const index = tabs.indexOf(event.target);
    if (index < 0) return;
    let next;
    switch (event.key) {
      case "ArrowRight": next = (index + 1) % tabs.length; break;
      case "ArrowLeft": next = (index + tabs.length - 1) % tabs.length; break;
      case "Home": next = 0; break;
      case "End": next = tabs.length - 1; break;
      case " ": next = index; break;
      default: return;
    }
    event.preventDefault();
    tabs[next].click();
  });
}

function revealPanel(hash) {
  let panel = document.getElementById(hash.slice(1));
  while (panel && panelTabs.has(panel)) {
    panelTabs.get(panel)();
    panel = panel.parentElement.closest('[role="tabpanel"]');
  }
}

function restoreLocation() {
  const firstTab = document.querySelector('.tabs a');
  if (firstTab) revealPanel(location.hash || firstTab.hash);
}

restoreLocation();
window.addEventListener("hashchange", restoreLocation);

// Reveal nested panels before following a finding or tab link.
document.addEventListener("click", event => {
  if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  const link = event.target.closest("a[href^='#aspect-']");
  if (!link) return;
  event.preventDefault();
  revealPanel(link.hash);
  const panel = document.getElementById(link.hash.slice(1));
  if (location.hash !== link.hash) history.pushState(null, "", link.hash);
  const tab = document.getElementById(panel.getAttribute("aria-labelledby"));
  if (link !== tab) panel.scrollIntoView({ block: "start" });
  tab.focus({ preventScroll: true });
});
