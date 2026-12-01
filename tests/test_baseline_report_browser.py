"""Optional real-browser acceptance on the same synthetic release as the API tests."""
import os
import re
from pathlib import Path
from time import perf_counter

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright, expect
from tests.test_baseline_report import service, sources  # noqa: F401 (shared pytest fixtures)


def screenshot(page, name):
    output = os.getenv("SJD_REPORT_SCREENSHOTS")
    if output:
        target = Path(output)
        target.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=target / (name + ".png"), full_page=True)


def test_linked_browser_workflows(service):
    with sync_playwright() as playwright:
        path = os.getenv("SJD_CHROMIUM") or playwright.chromium.executable_path
        if not Path(path).is_file():
            pytest.skip("Chromium is unavailable. Install it with playwright or set SJD_CHROMIUM.")
        browser = playwright.chromium.launch(executable_path=path, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 900}, accept_downloads=True)
        errors, requests = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: requests.append(request.url))
        start = perf_counter()
        page.goto(service)
        expect(page.get_by_text("48 / 48 baseline patients selected")).to_be_visible()
        expect(page.locator(".js-plotly-plot")).to_have_count(6)
        print(f"Synthetic first useful render: {perf_counter() - start:.2f} s")
        screenshot(page, "01-overview-desktop")

        page.get_by_role("button", name="Baseline phenotype").click()
        expect(page.locator(".slot[data-chart=activity] h3")).to_contain_text("ESSDAI")
        page.get_by_label("Variable for Disease activity & active domains").select_option("esspri_fatigue")
        page.get_by_label("Variable for Patient-reported burden").select_option("sf36_pcs")
        page.get_by_role("button", name="Add plot").click()
        page.get_by_role("button", name="Numeric laboratory profile", exact=True).click()
        page.get_by_label("Variable for Numeric laboratory profile").select_option("igg")
        start = perf_counter()
        page.get_by_role("checkbox", name="Pop2").check()
        expect(page.get_by_text("12 / 48 baseline patients selected")).to_be_visible()
        expect(page.locator('.slot[data-chart="lab_numeric"] .caption')).to_contain_text("matched baseline subset")
        expect(page.get_by_role("heading", name="Filtered descriptive summary")).to_be_visible()
        print(f"Synthetic linked filter update: {perf_counter() - start:.2f} s")
        screenshot(page, "02-baseline-linked")
        with page.expect_download() as exported:
            page.get_by_role("button", name="Export summary").click()
        assert "N patients,12,0,12" in exported.value.path().read_text()

        page.get_by_role("button", name="Reset filters").click()
        page.get_by_role("button", name="Follow-up", exact=True).click()
        expect(page.locator(".slot")).to_have_count(5)
        expect(page.locator(".slot[data-chart=timeline] .caption")).to_contain_text("verified visit number")
        screenshot(page, "03-followup")
        retention = page.locator('.slot[data-chart="retention"]')
        retention.get_by_text("Inspect data and thresholds").click()
        mark = retention.get_by_role("button", name="2 years", exact=True)
        mark.focus()
        page.keyboard.press("Enter")
        expect(page.locator("#inspect-content")).to_contain_text("denominator 48")
        page.get_by_role("button", name="Filter cohort", exact=True).click()
        expect(page.locator("#chips")).to_contain_text("730")
        expect(retention.locator(".caption")).to_contain_text("Selected by observed history")
        expect(page.get_by_role("heading", name="Filtered follow-up summary")).to_be_visible()
        page.get_by_role("button", name="Add plot").click()
        page.get_by_role("button", name="Baseline data availability", exact=True).click()
        expect(page.locator(".slot[data-chart=coverage] .caption")).to_contain_text("matched baseline subset")
        page.get_by_role("button", name="Reset filters").click()

        page.get_by_role("button", name="Laboratory profiles", exact=True).click()
        expect(page.locator(".slot[data-chart=lab_numeric]")).to_have_count(4)
        expect(page.locator(".slot[data-chart=lab_numeric]").first.locator(".caption")).to_contain_text("95% patient-cluster bootstrap CI")
        screenshot(page, "04-laboratory")
        categorical = page.locator(".slot[data-chart=lab_category]")
        categorical.get_by_text("Inspect data and thresholds").click()
        categorical.get_by_role("button", name="Positive elevated", exact=True).first.click()
        page.get_by_role("button", name="Filter cohort", exact=True).click()
        expect(page.locator("#chips")).to_contain_text("Positive elevated")
        page.get_by_role("button", name="Add plot").click()
        page.get_by_role("button", name="Serology through baseline", exact=True).click()
        expect(page.locator(".slot[data-chart=serology] .caption")).to_contain_text("Selected by observed history")
        page.get_by_role("button", name="Add plot").click()
        page.get_by_role("button", name="Baseline Pop × retrospective history", exact=True).click()
        expect(page.locator(".slot[data-chart=crosswalk] .js-plotly-plot")).to_have_count(1)
        page.get_by_role("button", name="Reset filters").click()

        for title in ["Systemic activity × symptom burden", "Observed follow-up"]:
            page.get_by_role("button", name="Add plot").click()
            page.get_by_role("button", name=title, exact=True).click()
        page.get_by_role("button", name="Explore", exact=True).click()
        expect(page.get_by_role("heading", name="Custom exploration")).to_be_visible()
        expect(page.locator(".slot")).to_have_count(10)
        expect(page.get_by_role("button", name="Add plot")).to_be_disabled()
        screenshot(page, "05-explore")
        page.locator(".slot").last.get_by_role("button", name="Move earlier").click()
        joint = page.locator(".slot[data-chart=joint] .graph")
        expect(page.locator("#workspace")).to_have_attribute("aria-busy", "false")
        expect(joint).to_have_attribute("data-rendered-revision", re.compile(r"\d+"))
        joint.evaluate("""node => {
          const point = node.data[0].customdata.flat().find(cell => cell?.value > 0);
          node.emit('plotly_selected', {points: [{customdata: point}]});
        }""")
        expect(page.get_by_role("button", name="Filter cohort", exact=True)).to_be_visible()
        page.get_by_role("button", name="Filter cohort", exact=True).click()
        expect(page.locator("#chips")).to_contain_text("ESSDAI × ESSPRI")
        page.get_by_role("button", name="Reset filters").click()
        page.locator(".slot").first.get_by_role("button", name="Maximize").click()
        expect(page.locator(".slot.focused")).to_have_count(1)
        page.get_by_role("button", name="Present", exact=True).click()
        expect(page.locator(".slot .caption").first).to_be_visible()
        assert page.locator(".slot").first.evaluate("""card => {
          const graph = card.querySelector('.graph');
          return graph.getBoundingClientRect().bottom <= card.getBoundingClientRect().bottom;
        }""")
        page.wait_for_function("""() => {
          const graph = document.querySelector('.slot.focused .graph');
          const surface = graph.querySelector('.svg-container');
          return Math.abs(surface.getBoundingClientRect().width - graph.clientWidth) < 2;
        }""")
        screenshot(page, "05-mixed-presentation")
        page.get_by_role("button", name="Exit presentation").click()

        # Delay an obsolete query without delaying the more recent selection.
        page.evaluate("""() => {
          const original = window.fetch;
          window.fetch = async (url, init) => {
            const filters = url.endsWith('/api/query') ? JSON.parse(init.body).filters : [];
            const pop = filters.find(rule => rule.field === 'pop_status');
            if (pop?.values.join() !== 'Pop1') return original(url, init);
            const reply = await original(url, {...init, signal: undefined});
            await new Promise(resolve => setTimeout(resolve, 700));
            return reply;
          };
        }""")
        page.get_by_role("checkbox", name="Pop1").check()
        page.get_by_role("checkbox", name="Pop3").check()
        expect(page.get_by_text("24 / 48 baseline patients selected")).to_be_visible()
        expect(page.locator(".slot[data-chart=crosswalk] .caption")).to_contain_text("Selected patients")
        page.wait_for_timeout(750)
        expect(page.get_by_text("24 / 48 baseline patients selected")).to_be_visible()
        page.get_by_role("button", name="Reset filters").click()

        page.get_by_role("button", name="Table 1 & QC").click()
        expect(page.get_by_role("heading", name="Official Step 11 Table 1")).to_be_visible()
        page.get_by_role("searchbox", name="Search summary").fill("Schirmer")
        page.get_by_role("button", name="ocular_schirmer_min", exact=True).click()
        expect(page.locator("#inspect-content")).to_contain_text("Coverage by baseline population")
        screenshot(page, "06-table-inspector")
        page.get_by_role("button", name="Close inspector").click()

        for width in [1024, 390]:
            page.set_viewport_size({"width": width, "height": 900})
            page.get_by_role("button", name="Baseline phenotype").click()
            expect(page.locator(".js-plotly-plot")).to_have_count(6)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            screenshot(page, f"07-baseline-{width}")
        assert all(request.startswith(service + "/") for request in requests)
        assert not errors, errors
        browser.close()
