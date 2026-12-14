"""Run with uv run --locked --with playwright python tests/browser/dashboard.py."""

import re
import sys
import wave
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from mondegrin.aspects import (
    NamedEntityPresence,
    OverlappingSpeechRatio,
    Partition,
    ReferenceLength,
)
from mondegrin.dashboard import build_data
from mondegrin.records import Record, TagMention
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
    cells = page.locator("button[data-axis]")
    expect(page.locator("main h1, .legend")).to_have_count(0)
    corner = page.locator(".headings .row-title").first
    label = corner.get_by_text("WER and clips")
    reset = corner.get_by_role("button", name="Reset filters")
    expect(label).to_be_visible()
    pressed = page.locator('.bucket[aria-pressed="true"]')
    expect(reset).to_be_hidden()
    origin = cells.first.bounding_box()
    assert cells.count() == 7
    empty = cells.nth(2)
    assert empty.is_disabled()
    color = "cell => getComputedStyle(cell).backgroundColor"
    empty_color = empty.evaluate(color)
    expect(empty.locator(".value")).to_have_text("—")
    expect(empty.locator(".size")).to_have_text("0")
    expect(page.locator(".headings")).to_have_count(2)
    expect(page.locator(".headings").first).to_contain_text("Group 2")
    expect(page.locator(".headings").last).not_to_contain_text("Group 2")
    expect(cells.first.locator(".value")).to_have_text("37.5%")
    expect(cells.first.locator(".size")).to_have_text("3")
    high_color = cells.first.evaluate(color)
    empty.tap(force=True)
    expect(empty).to_have_accessible_name(re.compile("Group 2"))
    expect(empty).to_have_attribute("aria-pressed", "false")
    cells.nth(1).focus()
    page.keyboard.press("Tab")
    expect(empty).to_be_focused()
    expect(page.get_by_role("tooltip")).to_have_count(0)
    page.keyboard.press("Space")
    expect(pressed).to_have_count(0)
    expect(page.locator("header .totals, #overall, #count")).to_have_count(0)
    cells.first.click()
    cells.nth(3).press("Space")
    expect(cells.nth(3)).to_be_focused()
    expect(pressed).to_have_count(2)
    expect(reset).to_be_visible()
    expect(label).to_be_hidden()
    assert cells.first.bounding_box() == origin
    cells.nth(6).hover()
    expect(page.locator('[role="tooltip"], .bucket[title]')).to_have_count(0)
    expect(cells.nth(6).locator(".value")).to_have_text("0.0%")
    expect(cells.nth(6).locator(".size")).to_have_text("1")
    assert cells.nth(6).evaluate(color) != empty_color
    cells.nth(5).press("Enter")
    expect(cells.first).to_have_accessible_name(re.compile("200.00%"))
    expect(cells.first.locator(".value")).to_have_text("200.0%")
    assert cells.first.evaluate(color) == high_color
    reset.click()
    expect(label).to_be_visible()
    expect(reset).to_be_hidden()
    assert cells.first.bounding_box() == origin
    expect(pressed).to_have_count(0)
    cells.first.click()
    cells.nth(4).click()
    missing = cells.nth(5)
    missing.hover()
    expect(page.get_by_role("tooltip")).to_have_count(0)
    assert missing.evaluate(color) == empty_color
    expect(missing.locator(".size")).to_have_text("0")
    expect(missing).to_have_accessible_name(re.compile("All.*100.00%"))
    page.keyboard.press("Escape")
    expect(pressed).to_have_count(0)
    expect(reset).to_be_hidden()
    expect(cells.first.locator(".size")).to_have_text("3")


def check_transition(page, output):
    page.emulate_media(reduced_motion="no-preference")
    page.goto(output.as_uri())
    colors = page.evaluate("""async () => {
        const cells = document.querySelectorAll('.bucket');
        const color = () => getComputedStyle(cells[6]).backgroundColor;
        const samples = [color()];
        cells[0].click();
        cells[3].click();
        const start = performance.now();
        while (performance.now() - start < 500) {
            await new Promise(requestAnimationFrame);
            samples.push(color());
        }
        return samples;
    }""")
    assert len(set(colors)) > 2
    assert colors[-1] != colors[0]
    fades = page.evaluate("""async () => {
        const reset = document.querySelector('#clear');
        const label = reset.nextElementSibling;
        const cell = document.querySelector('.bucket');
        const sample = () => [Number(getComputedStyle(reset).opacity),
                              Number(getComputedStyle(label).opacity),
                              cell.getBoundingClientRect().top];
        async function track(button) {
            const frames = [sample()];
            button.click();
            do {
                await new Promise(requestAnimationFrame);
                frames.push(sample());
            } while (reset.getAnimations().length);
            return frames;
        }
        return [await track(reset), await track(cell)];
    }""")
    for frames, end in zip(fades, [0, 1], strict=True):
        assert frames[-1][:2] == [end, 1 - end]
        assert any(0 < button < 1 and 0 < label < 1 for button, label, _ in frames)
        assert len({top for _, _, top in frames}) == 1
    # Line 4 moves up when filtering out line 3, then back down on reset.
    motion = page.evaluate("""async () => {
        const results = document.querySelector('#results');
        const line = n => results.querySelector('.recordings [data-line="' + n + '"]');
        const top = () => line(4).getBoundingClientRect().top;
        await Promise.all(results.getAnimations({subtree:true}).map(a => a.finished));
        const start = top();
        document.querySelector('#clear').click();
        const initial = top();
        const entering = getComputedStyle(line(3)).opacity;
        const positions = [];
        do {
            await new Promise(requestAnimationFrame);
            positions.push(top());
        } while (line(4).getAnimations().length);
        const first = document.querySelector('.bucket');
        first.click();
        const leaving = results.querySelector('.leaving');
        const inert = leaving.inert;
        first.click();
        first.click();
        await Promise.all(results.getAnimations({subtree:true}).map(a => a.finished));
        return {start, initial, entering, positions, inert, end:top()};
    }""")
    assert motion["initial"] == motion["start"] == motion["end"]
    assert motion["entering"] == "0" and motion["inert"]
    assert any(
        motion["start"] < y < motion["positions"][-1] for y in motion["positions"]
    )
    expect(page.locator(".leaving")).to_have_count(0)
    expect(page.locator("#results article")).to_have_count(2)
    page.emulate_media(reduced_motion="reduce")
    page.locator("#clear").click()
    assert not page.locator("#results").evaluate(
        "r => r.getAnimations({subtree:true}).length"
    )


def check_pagination(page):
    page.emulate_media(reduced_motion="no-preference")
    for width in [1440, 390]:
        page.set_viewport_size({"width": width, "height": 900})
        page.locator("#results").evaluate("el => el.scrollIntoView()")
        for direction in [1, -1]:
            movement = page.evaluate(
                """direction => {
                const buttons = document.querySelectorAll('.pager button');
                const button = buttons[direction === 1 ? 1 : 0];
                const x = button.getBoundingClientRect().left;
                button.click();
                const old = document.querySelector('.outgoing');
                const incoming = document.querySelector('.recordings');
                for (const list of [old, incoming]) {
                    const slide = list.getAnimations()[0];
                    slide.pause();
                    slide.currentTime = 175;
                }
                const origin = document.querySelector('.pages').getBoundingClientRect().left;
                return [old.inert, button.getBoundingClientRect().left - x,
                        old.getBoundingClientRect().left - origin,
                        incoming.getBoundingClientRect().left - origin];
            }""",
                direction,
            )
            inert, shift, outgoing, incoming = movement
            assert inert and shift == 0
            assert outgoing * direction < 0 < incoming * direction
            page.evaluate("""() => {
                for (const a of document.querySelector('.pages').getAnimations({subtree:true}))
                    a.finish();
            }""")
            expect(page.locator(".outgoing")).to_have_count(0)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.evaluate("""() => {
            const [prev, next] = document.querySelectorAll('.pager button');
            next.click();
            prev.click();
            next.click();
        }""")
        expect(page.locator(".recordings article")).to_have_count(2)
        page.locator(".bucket").first.evaluate("button => button.click()")
        expect(page.locator(".outgoing")).to_have_count(0)
        expect(page.locator(".recordings article")).to_have_count(25)
        page.locator("#clear").evaluate("button => button.click()")
    page.emulate_media(reduced_motion="reduce")
    page.set_viewport_size({"width": 1440, "height": 900})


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
    rows[0].reference = "start " + "yes " * 40 + "three hundred"
    rows[0].prediction = raw + " " + "yes " * 40 + "300"
    rows[2].prediction = ""
    groups = Partition(groups={"First": rows[:-1], "Last": rows[-1:]})
    data = build_data("data", rows, [(ReferenceLength(), groups)] * 2, 0, output)
    output.write_text(render(data))
    page.goto(output.as_uri())
    check_pagination(page)
    page.reload()
    entries = page.locator("#results article")
    assert entries.count() == 25
    assert page.locator("audio[src],img").count() == 0
    assert entries.first.get_attribute("data-line") == "1"
    for width in [390, 1440]:
        page.set_viewport_size({"width": width, "height": 900})
        sizes = entries.evaluate_all("""cards => cards.slice(0, 3).map(card => {
            const line = card.querySelector('.alignment');
            return [line.scrollWidth > line.clientWidth, card.getBoundingClientRect().height,
                    line.scrollHeight > line.clientHeight];
        })""")
        assert [overflow for overflow, _, _ in sizes] == [True, False, False]
        assert len({height for _, height, _ in sizes}) == 1
        assert not any(vertical for _, _, vertical in sizes)
    entries.first.locator("summary").click()
    expect(entries.first).to_contain_text(raw)
    for edit in ["Insertion", "Deletion", "Substitution"]:
        assert page.locator(f'[title="{edit}"]').count()
    expect(entries.nth(1).locator(".error-nav button").first).to_be_disabled()
    expect(entries.nth(1).locator(".error-nav button").last).to_be_disabled()
    player = entries.first.locator(".media")
    play = player.locator(".play")
    seek = player.get_by_role("slider")
    expect(player.locator("time")).to_have_text("0:00 / 0:10")
    height = player.bounding_box()["height"]
    seek.click()
    expect(player.locator("audio")).not_to_have_attribute("src", re.compile(".+"))
    play.click()
    page.wait_for_function("document.querySelector('audio').currentTime > 4")
    expect(play).to_have_accessible_name(re.compile("^Pause "))
    assert player.bounding_box()["height"] == height
    assert page.locator("audio[controls]").count() == 0
    line = entries.first.locator(".alignment")
    nav = entries.first.locator(".error-nav")
    current = line.locator('[aria-current="true"]')
    expect(nav.get_by_role("status")).to_have_text("1 of 2")
    scroll = page.evaluate("[scrollY, results.scrollTop]")
    nav.get_by_text("Previous error", exact=False).click()
    expect(current).to_contain_text("three hundred")
    expect(nav.get_by_role("status")).to_have_text("2 of 2")
    assert line.evaluate("el => el.scrollLeft > 0")
    assert current.evaluate("""el => {
        const bar = getComputedStyle(el, '::after');
        return parseFloat(bar.height) > 0 && parseFloat(bar.bottom) < -parseFloat(bar.height);
    }""")
    nav.get_by_text("Next error", exact=False).click()
    expect(nav.get_by_role("status")).to_have_text("1 of 2")
    assert line.evaluate("el => el.scrollLeft === 0")
    assert page.evaluate("[scrollY, results.scrollTop]") == scroll
    assert player.locator("audio").evaluate("a=>!a.paused")
    play.click()
    expect(play).to_have_accessible_name(re.compile("^Play "))
    seek.press("Home")
    assert player.locator("audio").evaluate("a=>a.currentTime") == 0
    play.click()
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
    cells = page.locator("button[data-axis]")
    cells.first.click()
    page.get_by_role("button", name="Next", exact=True).click()
    assert entries.count() == 2
    assert entries.first.get_attribute("data-line") == "26"
    entries.first.locator(".play").click()
    page.wait_for_function("!document.querySelector('audio').paused")
    player = page.locator("audio").first.element_handle()
    cells.last.click()
    assert player.evaluate("a=>a.paused")
    expect(page.locator("#results")).to_contain_text("No matching recordings")
    page.locator("#clear").tap()
    assert entries.first.get_attribute("data-line") == "1"
    cells.last.tap()
    expect(page.locator("#results")).to_contain_text("No errors")
    aspect = ReferenceLength()
    output.write_text(
        render(build_data("empty", [], [(aspect, aspect.group([]))], 0, output))
    )
    page.reload()
    expect(page.locator("#results")).to_contain_text("No recordings to analyze")


def check_overlap_group(page, output):
    row = Record(
        line=1,
        audio=output.with_suffix(".wav"),
        reference="yes",
        prediction="yes",
        length=1,
        errors=0,
    )
    row.annotations.audio.overlapping_speech_ratio = 0.25
    parts = [(a, a.group([row])) for a in (ReferenceLength(), OverlappingSpeechRatio())]
    output.write_text(render(build_data("test", [row], parts, 0, output)))
    page.goto(output.as_uri())
    expect(page.locator(".headings")).to_have_count(2)
    expect(page.locator(".headings").last.locator(":scope > span")).to_have_text(
        ["Detected", "Not detected"]
    )
    expect(page.locator("#plots > .plot")).to_have_count(2)
    overlap = page.locator(".plot").last
    expect(overlap.locator("h2")).to_have_text("Overlapping speech")
    expect(overlap.locator(".size")).to_have_text(["1", "0"])


def check_entity_group(page, output):
    rows = []
    for line, (word, tag) in enumerate([("one", "CARDINAL"), ("Alice", "PERSON")], 1):
        row = Record(
            line=line,
            audio=output.with_suffix(".wav"),
            reference=word,
            prediction=word,
            length=1,
            errors=0,
        )
        row.annotations.text.tag_mentions = [
            TagMention(label=tag, text=word, correct=True)
        ]
        rows.append(row)
    aspects = [
        NamedEntityPresence(title="Numericals", tags=["CARDINAL"]),
        NamedEntityPresence(title="Names and organizations", tags=["PERSON", "ORG"]),
        ReferenceLength(quantiles=[0.5]),
    ]
    parts = [(aspect, aspect.group(rows)) for aspect in aspects]
    output.write_text(render(build_data("test", rows, parts, 0, output)))
    page.goto(output.as_uri())
    group = page.get_by_role("region", name="Named entities")
    expect(group.locator(".headings")).to_have_count(1)
    expect(group.locator(".headings > span")).to_have_text(["Detected", "Not detected"])
    expect(group.locator("h2")).to_have_text(["Numericals", "Names and organizations"])
    expect(page.locator(".headings")).to_have_count(2)
    for width in [390, 1440]:
        page.set_viewport_size({"width": width, "height": 900})
        assert page.locator("#plots").evaluate("el => el.scrollWidth <= el.clientWidth")
        label = group.locator("strong").bounding_box()
        header = group.locator(".headings").bounding_box()
        if width == 390:
            assert label["y"] + label["height"] <= header["y"]
        else:
            assert label["x"] + label["width"] <= header["x"]
    cells = group.locator(".bucket")
    cells.first.press("Space")
    expect(cells.nth(2).locator(".size")).to_have_text("0")
    cells.last.click()
    expect(group.locator('[aria-pressed="true"]')).to_have_count(2)
    page.keyboard.press("Escape")
    expect(cells.nth(2).locator(".size")).to_have_text("1")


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
        expect(page.locator(".headings")).to_have_count(1)
        expect(page.locator(".headings")).to_contain_text(
            "0–10%" if bins == 10 else "0–1%"
        )
        for width in [1440, 1280, 900, 390]:
            page.set_viewport_size({"width": width, "height": 900})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            matrix = page.locator("#plots")
            if width >= 1280:
                assert (
                    matrix.bounding_box()["x"] + matrix.bounding_box()["width"]
                    <= page.locator("#results").bounding_box()["x"]
                )
                if bins == 10:
                    assert matrix.evaluate("s=>s.scrollWidth <= s.clientWidth")
                    assert page.locator(".bucket").last.bounding_box()["y"] < 850
            page.screenshot(path=output.with_name(f"layout-{bins}-{width}.png"))
        page.locator("#jump-results").click(timeout=1500)
        expect(page.locator("#results h2")).to_be_in_viewport()
        page.get_by_role("link", name="Back to filters").click()
        expect(page.locator("#jump-results")).to_be_in_viewport()
        last = page.locator(".plot").first.locator(".bucket").last
        last.tap()
        expect(last).to_have_attribute("aria-pressed", "true")
        expect(page.get_by_role("tooltip")).to_have_count(0)
        expect(last).to_have_accessible_name(
            re.compile(f"Reference length {100 - 100 // bins}–100%")
        )
        assert page.locator("article").first.get_attribute("data-line") == str(bins)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        line = page.locator(".alignment").first
        assert line.bounding_box()["height"] < 80
        if bins == 100:
            assert line.evaluate("s=>s.scrollWidth > s.clientWidth && s.scrollLeft > 0")
            assert line.evaluate("""el => {
                const bounds = el.getBoundingClientRect();
                const error = el.querySelector('[aria-current]').getBoundingClientRect();
                return error.left >= bounds.left && error.right <= bounds.right;
            }""")
        reset = page.get_by_role("button", name="Reset filters")
        expect(reset).to_be_in_viewport()
        position = last.bounding_box()
        button = reset.bounding_box()
        page.touchscreen.tap(button["x"] + button["width"] / 2, button["y"] + 16)
        expect(last).to_have_attribute("aria-pressed", "false")
        assert last.bounding_box() == position


def check_real(page, output):
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(output.resolve().as_uri())
    page.wait_for_selector("#results article")
    load = page.evaluate("performance.now()")
    assert page.locator(".bucket").count() == 80
    assert page.evaluate(
        "[baseline.total.count,baseline.total.errors,baseline.total.words]"
    ) == [19870, 50708, 404103]
    expect(page.locator("header")).to_have_text("Mondegrin", use_inner_text=True)
    samples = page.evaluate("""async () => {
      const frame = () => new Promise(requestAnimationFrame);
      const cell = document.querySelector('.bucket[aria-disabled=false]');
      const times = [];
      for(let i=0;i<30;i++){
        const start=performance.now();
        cell.click();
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
        browser = pw.chromium.launch(ignore_default_args=["--hide-scrollbars"])
        page = browser.new_page(
            viewport={"width": 1440, "height": 900},
            offline=True,
            has_touch=True,
            reduced_motion="reduce",
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        check_filters(page, Path(tmp) / "report.html")
        check_transition(page, Path(tmp) / "report.html")
        check_recordings(page, Path(tmp) / "clips.html")
        check_overlap_group(page, Path(tmp) / "overlap.html")
        check_entity_group(page, Path(tmp) / "entities.html")
        check_layout(page, Path(tmp) / "plots.html")
        if len(sys.argv) > 1:
            check_real(page, Path(sys.argv[1]))
        assert not errors, errors
        browser.close()
        print("Browser checks passed")


if __name__ == "__main__":
    main()
