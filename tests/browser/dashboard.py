"""Run with uv run --locked --with playwright python tests/browser/dashboard.py."""

import re
import sys
import wave
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from mondegrin.aspects import Partition, ReferenceLength
from mondegrin.dashboard import build_data
from mondegrin.records import Record
from mondegrin.report import render


def fixture(output):
    items = [
        (1, 2, [0, 0, 0]),
        (3, 0, [0, 0, 1]),
        (2, 1, [1, 0, 0]),
        (4, 1, [0, 1, 1]),
        (1, 1, [1, 1, 0]),
    ]
    rows = [
        Record(
            line=i,
            audio=output.with_name(f"{i}.wav"),
            length=w,
            errors=e,
            reference="yes " * w,
            prediction="yes " * w + "no " * e,
        )
        for i, (w, e, _) in enumerate(items, 1)
    ]
    parts = []
    for axis, size in enumerate([3, 2, 2]):
        groups = {
            f"Group {j}": [
                r for r, (_, _, ids) in zip(rows, items, strict=True) if ids[axis] == j
            ]
            for j in range(size)
        }
        parts.append((ReferenceLength(), Partition(groups=groups)))
    output.write_text(render(build_data("test", rows, parts, 0, output)))


def check_filters(page, output):
    fixture(output)
    page.goto(output.as_uri())
    bars = page.locator("button[data-axis]")
    assert bars.count() == 7
    empty = bars.nth(2)
    assert empty.is_disabled()
    empty.tap(force=True)
    expect(page.locator("#tooltip")).to_contain_text("Group 2", timeout=1000)
    expect(empty).to_have_attribute("aria-pressed", "false")
    bars.nth(1).focus()
    page.keyboard.press("Tab")
    expect(empty).to_be_focused()
    expect(page.locator("#tooltip")).to_contain_text("0 recordings")
    page.keyboard.press("Space")
    expect(page.locator("#chips button")).to_have_count(0)
    expect(page.locator("#overall")).to_have_text("45.45%")
    bars.first.click()
    bars.nth(3).press("Space")
    expect(bars.nth(3)).to_be_focused()
    expect(page.locator("#selection")).to_contain_text("50.00%")
    expect(page.locator("#selection")).to_contain_text("2 recordings")
    expect(page.locator("#chips button")).to_have_count(2)
    bars.nth(6).hover()
    expect(page.locator("#tooltip")).to_contain_text("0.00%")
    bars.nth(5).press("Enter")
    expect(bars.first).to_have_accessible_name(re.compile("200.00%"))
    assert float(page.locator(".ceiling").first.inner_text().strip("%")) >= 200
    page.locator("#clear").click()
    expect(page.locator("#chips button")).to_have_count(0)


def check_recordings(page, output):
    audio = output.with_name("test #ю.wav")
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", ""))
        stream.writeframes(bytes(160000))
    raw = "</script><img src=x>"
    rows = [
        Record(
            line=i,
            audio=audio if i != 2 else output.with_name("missing.wav"),
            reference="yes",
            prediction="no" if i != 28 else "yes",
            length=1,
            errors=int(i != 28),
        )
        for i in range(1, 29)
    ]
    rows[0].prediction = raw
    rows[2].prediction = ""
    groups = Partition(groups={"First": rows[:-1], "Last": rows[-1:]})
    data = build_data("data", rows, [(ReferenceLength(), groups)] * 2, 0, output)
    output.write_text(render(data))
    page.goto(output.as_uri())
    entries = page.locator("#results article")
    assert entries.count() == 25
    assert page.locator("audio[src],img").count() == 0
    assert entries.first.get_attribute("data-line") == "1"
    entries.first.locator("summary").click()
    expect(entries.first).to_contain_text(raw)
    for edit in ["Insertion", "Deletion", "Substitution"]:
        assert page.locator(f'[title="{edit}"]').count()
    entries.first.locator(".play").click()
    page.wait_for_function("!document.querySelector('audio').paused")
    entries.nth(1).locator(".play").click()
    expect(entries.nth(1)).to_contain_text("Audio unavailable")
    expect(entries.nth(1)).to_contain_text("yes")
    output.with_name("missing.wav").write_bytes(audio.read_bytes())
    entries.nth(1).locator(".play").click()
    page.wait_for_function(
        "document.querySelectorAll('audio')[1].currentTime > 0", timeout=3000
    )
    expect(entries.nth(1)).not_to_contain_text("Audio unavailable", timeout=1000)
    bars = page.locator("button[data-axis]")
    bars.first.click()
    page.get_by_role("button", name="Next", exact=True).click()
    assert entries.count() == 2
    assert entries.first.get_attribute("data-line") == "26"
    entries.first.locator(".play").click()
    page.wait_for_function("!document.querySelector('audio').paused")
    player = page.locator("audio").first.element_handle()
    bars.last.click()
    assert player.evaluate("a=>a.paused")
    expect(page.locator("#results")).to_contain_text("No matching recordings")
    page.locator("#clear").click()
    assert entries.first.get_attribute("data-line") == "1"
    bars.last.tap()
    expect(page.locator("#results")).to_contain_text("No errors")
    aspect = ReferenceLength()
    output.write_text(
        render(build_data("empty", [], [(aspect, aspect.group([]))], 0, output))
    )
    page.reload()
    expect(page.locator("#results")).to_contain_text("No recordings to analyze")


def check_layout(page, output):
    for bins in [10, 100]:
        aspect = ReferenceLength(quantiles=[i / bins for i in range(1, bins)])
        rows = [
            Record(
                line=i,
                audio=output.with_name(f"{i}.wav"),
                length=i,
                errors=1,
                reference="yes " * i,
                prediction="yes " * (i - 1) + "no",
            )
            for i in range(1, bins + 1)
        ]
        output.write_text(
            render(
                build_data("data", rows, [(aspect, aspect.group(rows))] * 8, 0, output)
            )
        )
        page.goto(output.as_uri())
        for width, columns in [(1440, 4), (1280, 4), (900, 2), (390, 1)]:
            page.set_viewport_size({"width": width, "height": 900})
            assert (
                page.locator(".plot").evaluate_all(
                    "p=>new Set(p.map(n=>n.offsetLeft)).size"
                )
                == columns
            )
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            if bins == 10:
                assert page.locator(".scroll").first.evaluate(
                    "s=>s.scrollWidth <= s.clientWidth"
                ), width
            page.screenshot(path=output.with_name(f"layout-{bins}-{width}.png"))
        last = page.locator(".plot").first.locator(".bar").last
        last.tap()
        expect(last).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#tooltip")).to_contain_text("words")
        assert page.locator("article").first.get_attribute("data-line") == str(bins)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def check_real(page, output):
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(output.resolve().as_uri())
    page.wait_for_selector("#results article")
    load = page.evaluate("performance.now()")
    assert page.locator(".bar").count() == 80
    assert page.evaluate(
        "[baseline.total.count,baseline.total.errors,baseline.total.words]"
    ) == [19870, 50708, 404103]
    expect(page.locator("#overall")).to_have_text("12.55%")
    samples = page.evaluate("""async () => {
      const frame = () => new Promise(requestAnimationFrame);
      const bar = document.querySelector('.bar[aria-disabled=false]');
      const times = [];
      for(let i=0;i<30;i++){
        const start=performance.now();
        bar.click();
        await frame();
        await frame();
        times.push(performance.now()-start);
      }
      return times;
    }""")
    print(
        f"Load {load:.0f} ms, median {median(samples):.1f} ms, p95 {sorted(samples)[28]:.1f} ms"
    )
    page.keyboard.press("Escape")
    if len(sys.argv) > 2:
        page.screenshot(path=Path(sys.argv[2]))


def main():
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(
            viewport={"width": 1440, "height": 900},
            offline=True,
            has_touch=True,
            reduced_motion="reduce",
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        check_filters(page, Path(tmp) / "report.html")
        check_recordings(page, Path(tmp) / "clips.html")
        check_layout(page, Path(tmp) / "plots.html")
        if len(sys.argv) > 1:
            check_real(page, Path(sys.argv[1]))
        assert not errors, errors
        browser.close()
        print("Browser checks passed")


if __name__ == "__main__":
    main()
