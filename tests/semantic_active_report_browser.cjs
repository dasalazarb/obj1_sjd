const assert = require("node:assert/strict");
const fs = require("node:fs");
const {chromium} = require("playwright");
async function main() {
  const browser = await chromium.launch({executablePath:process.argv[3],args:["--no-sandbox"],timeout:10000});
  try {
    const page = await browser.newPage();
    const errors=[], network=[];
    page.on("pageerror", error => errors.push(error.message));
    page.on("request", request => network.push(request.url()));
    await page.setContent(fs.readFileSync(process.argv[2],"utf8"), {waitUntil:"domcontentloaded"});
    const section=page.locator("#baseline");
    const pairs=section.locator(".value-details");
    const dot=section.locator(".plot-choice[data-pick-variable='sero__baseline_ana']");
    await dot.click();
    assert.equal(await dot.getAttribute("aria-pressed"),"true");
    assert.equal(await section.locator(".variable-select").inputValue(),"sero__baseline_ana");
    assert.equal(await section.locator(".outcome-select").inputValue(),"differences");
    assert.equal(await pairs.locator("tbody tr:visible").count(),1);
    assert.equal(await pairs.locator("tbody tr:visible").first().getAttribute("data-outcome"),"changed");
    await section.locator(".outcome-select").selectOption("all");
    assert.equal(await pairs.locator("tbody tr:visible").count(),2);
    const outcome=pairs.getByRole("columnheader",{name:"outcome",exact:true});
    await outcome.getByRole("button").click();
    assert.equal(await outcome.getAttribute("aria-sort"),"ascending");
    assert.equal(await pairs.locator("tbody tr:visible").first().getAttribute("data-outcome"),"changed");
    await outcome.getByRole("button").click();
    assert.equal(await outcome.getAttribute("aria-sort"),"descending");
    assert.equal(await pairs.locator("tbody tr:visible").first().getAttribute("data-outcome"),"unchanged");
    const raw=pairs.getByRole("columnheader",{name:"effective json",exact:true});
    await raw.getByRole("button").click();
    assert.equal(await pairs.locator("tbody tr:visible td:nth-child(3)").first().textContent(),"false");
    await raw.getByRole("button").click();
    assert.equal(await pairs.locator("tbody tr:visible td:nth-child(3)").first().textContent(),"true");
    await section.locator(".clear-selection").click();
    assert.equal(await dot.getAttribute("aria-pressed"),"false");
    await section.locator(".heat-choice").first().click();
    assert.equal(await section.locator(".outcome-select").inputValue(),"differences");
    await page.locator("[data-flow-stage='nonresult'][data-flow-outcome='new_empty']").evaluate(el=>el.dispatchEvent(new MouseEvent("click",{bubbles:true})));
    const nonresult=page.locator("#nonresult");
    assert.equal(await nonresult.locator(".outcome-select").inputValue(),"new_empty");
    assert.equal(await nonresult.locator(".value-details tbody tr:visible").count(),1);
    await page.locator("#search").fill("no_such_variable");
    assert.equal(await nonresult.locator(".value-details tbody tr:visible").count(),0);
    await page.locator("#reset-all").click();
    assert.equal(await section.locator(".variable-select").inputValue(),"");
    assert.equal(await nonresult.locator(".outcome-select").inputValue(),"all");
    for(const table of await page.locator("table").all()) {
      assert.equal(await table.locator("thead th").count(),await table.locator("thead th button").count());
    }
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
