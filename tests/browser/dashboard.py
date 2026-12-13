"""Run with uv run --locked --with playwright python tests/browser/dashboard.py."""

import re
from pathlib import Path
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
    assert bars.nth(2).is_disabled()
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
        assert not errors, errors
        browser.close()
        print("Browser checks passed")


if __name__ == "__main__":
    main()
