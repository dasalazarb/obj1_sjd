import {display, purge, renderPlot} from "./plots.js";

const $ = id => document.getElementById(id);
const create = (tag, content, className) => {
  const node = document.createElement(tag);
  if (content != null) node.textContent = content;
  if (className) node.className = className;
  return node;
};
const button = (label, run, className) => {
  const control = create("button", label, className);
  control.type = "button";
  control.addEventListener("click", run);
  return control;
};
const option = (value, label, disabled = false) => {
  const out = create("option", label);
  out.value = value;
  out.disabled = disabled;
  return out;
};
const unique = values => [...new Set(values)];
const pages = {
  overview: ["Baseline cohort", "Who is represented at the official clinical baseline, and which measures can support comparison?"],
  baseline: ["Baseline phenotype", "Explore systemic activity, symptoms, serology, glandular features and organ involvement in the released baseline cohort."],
  followup: ["Observed clinical follow-up", "Explore countable episodes, dated visits and observed retention from baseline. Retention uses all eligible patients and is descriptive."],
  lab: ["Laboratory profiles by clinical visit", "A, B and C are retrospective history groups. Clinical visit sequence is distinct from time since baseline."],
  table: ["Official summaries and data quality", "Review Table 1 overall or by population, then inspect coverage and variables in the current release."],
  explore: ["Custom exploration", "Combine baseline, follow-up and laboratory charts in one workspace. Inspect marks before applying a cohort filter."]
};
const state = {inspection: 0, manifest: null, filters: [], slots: [], page: "overview", revision: 0,
  controller: null, table: null, focus: null, editing: null, sort: null, brushSlot: null};
const cards = new Map();
let sequence = 0;
const newSlot = value => ({...value, id: "slot-" + (++sequence)});

function showNotice(message) {
  $("notice").textContent = message || "";
  $("notice").hidden = !message;
}

async function call(route, data, signal) {
  const init = data == null ? {signal} : {
    signal, method: "POST", headers: {"Content-Type": "application/json", "X-Report-CSRF": state.manifest.csrf},
    body: JSON.stringify({release: state.manifest.release, ...data})
  };
  const response = await fetch("/api/" + route, init);
  if (response.ok && route === "export") return response.blob();
  const result = await response.json();
  if (!response.ok) throw Error(result.error || result.message);
  return result;
}

function fieldTitle(field) {
  return state.manifest.fields[field]?.label || state.manifest.labs[field]?.label ||
    state.manifest.followup_fields[field] || field?.replaceAll("_", " ");
}

function filterTitle(filter) {
  const title = fieldTitle(filter.field);
  if (filter.op === "in") return title + " · " + filter.values.join(", ");
  if (filter.op === "range") return title + " · " + filter.bounds.slice(0, 2).map(display).join("–");
  if (filter.op === "gte") return title + " ≥ " + filter.value;
  if (filter.scope === "lab") return title + " · " + filter.group + " / visit " + filter.visit + (filter.value ? " / " + filter.value : "");
  if (filter.op === "rectangles") return "ESSDAI × ESSPRI · " + filter.boxes.length + " bins";
  if (filter.op === "visit_window") return "Visit " + filter.visit + " · " + filter.bounds.slice(0, 2).map(display).join("–") + " days";
  if (filter.op === "true") return "Gap >" + filter.field.match(/\d+/)?.[0] + " days";
  return title + " · " + filter.op;
}

const filterKey = filter => [filter.scope, filter.field, ...(filter.scope === "lab" ? [filter.group, filter.visit] : [])].join("/");
function commitFilter(filter) {
  const others = state.filters.filter(item => filterKey(item) !== filterKey(filter));
  const scopes = unique([...others, filter].map(item => item.scope));
  if (scopes.length > 1 && scopes.some(scope => scope !== "baseline" && !state.manifest.linked_modules.includes(scope))) {
    showNotice("These filters require reviewed linkage. Clear the filters from the other source first.");
    return;
  }
  state.filters = [...others, filter];
  $("inspector").close();
  update();
}

function updateFilters() {
  $("chips").replaceChildren(...state.filters.map(filter => {
    const control = button(filterTitle(filter) + " ×", () => {
      state.filters = state.filters.filter(item => item !== filter);
      update();
    });
    control.setAttribute("aria-label", "Clear " + filterTitle(filter));
    return control;
  }));
  $("reset").disabled = !state.filters.length;
  const current = state.filters.find(item => item.field === "pop_status")?.values || [];
  $("pop-filters").querySelectorAll("input").forEach(input => {input.checked = current.includes(input.value);});
  const all = $("pop-filters").querySelector("button");
  if (all) all.disabled = !current.length;
}

function sidebar() {
  const levels = state.manifest.fields.pop_status.levels || [];
  const checks = levels.map(level => {
    const label = create("label", null, "check");
    const input = create("input");
    input.type = "checkbox";
    input.value = level;
    input.addEventListener("change", () => {
      const values = [...$("pop-filters").querySelectorAll("input:checked")].map(node => node.value);
      if (values.length) commitFilter({scope: "baseline", field: "pop_status", op: "in", values});
      else {
        state.filters = state.filters.filter(filter => filter.field !== "pop_status");
        update();
      }
      updateFilters();
    });
    label.append(input, create("span", level));
    return label;
  });
  $("pop-filters").replaceChildren(button("All", () => {
    state.filters = state.filters.filter(filter => filter.field !== "pop_status");
    update();
  }), ...checks);
  $("block-filter").replaceChildren(option("", "All clinical blocks"),
    ...unique(Object.values(state.manifest.fields).map(field => field.block)).map(value => option(value, value)));
  catalog();
}

function catalog() {
  const needle = $("field-search").value.trim().toLowerCase();
  const block = $("block-filter").value;
  const items = Object.entries(state.manifest.fields).filter(([id, field]) =>
    (!block || block === field.block) && [id, field.label].some(name => name.toLowerCase().includes(needle)));
  $("catalog").replaceChildren(...items.map(([id, field]) => button(
    field.label + (field.available ? "" : " · unavailable"), () => inspect({field: id, label: field.label}))));
  if (!items.length) $("catalog").append(create("p", "No matching clinical variables.", "muted"));
}

function setPreset(name) {
  const pinned = state.slots.filter(slot => slot.pinned);
  const choices = (state.manifest.presets[name] || []).filter(value =>
    !pinned.some(slot => slot.chart === value.chart && slot.field === value.field));
  state.slots = [...pinned, ...choices.slice(0, 10 - pinned.length).map(newSlot)];
  state.focus = null;
  $("preset").value = name;
}

function setPage(page, resetLayout = true) {
  state.page = page;
  if (resetLayout && page === "followup") setPreset("followup");
  if (resetLayout && page === "lab") setPreset("lab");
  if (resetLayout && page === "baseline") setPreset("baseline");
  $("navigation").querySelectorAll("button").forEach(node => {
    if (node.dataset.page === page) node.setAttribute("aria-current", "page");
    else node.removeAttribute("aria-current");
  });
  $("page-kicker").textContent = ({overview: "COHORT OVERVIEW", followup: "STEP 12", lab: "STEP 01", table: "RELEASE EVIDENCE"})[page] || "LINKED CLINICAL EXPLORATION";
  $("page-title").textContent = pages[page][0];
  $("page-description").textContent = pages[page][1];
  $("overview-extra").hidden = page !== "overview";
  $("workspace").hidden = page === "table";
  $("qc").open = page === "table";
  if (page === "followup" && state.manifest.modules.followup === "ready") $("table-view").value = "followup";
  else if ($("table-view").value === "followup") $("table-view").value = "overall";
  update();
}

function renderKpis() {
  const info = state.manifest.kpis;
  $("kpis").replaceChildren(...[
    ["Official baseline patients", info.patients], ["Countable clinical episodes (Step 12)", info.episodes],
    ["Dated clinical episodes (Step 12)", info.dated_episodes], ["Published / dictionary variables",
      display(info.published_fields) + " / " + display(info.dictionary_fields)]
  ].map(([label, value]) => {
    const box = create("div", null, "kpi");
    box.append(create("strong", display(value)), create("span", label));
    return box;
  }));
}

function renderQC() {
  const items = Object.entries(state.manifest.modules).map(([name, status]) => [name, status]);
  for (const item of state.manifest.qc) {
    items.push([item.field ? fieldTitle(item.field) + " · " + item.check : item.check,
      item.status + (item.count == null ? "" : " · " + item.count)]);
  }
  items.push(["Reviewed cross-module linkage", state.manifest.linkage]);
  $("qc-content").replaceChildren(...items.map(([name, status]) => create("p", name + " · " + status, "muted")));
}

function fieldsFor(slot) {
  const spec = state.manifest.charts[slot.chart];
  if (!["lab_numeric", "lab_category", "lab_coverage"].includes(slot.chart)) return spec.fields;
  return Object.keys(state.manifest.labs).filter(field => slot.chart === "lab_coverage" ||
    state.manifest.labs[field][slot.chart === "lab_numeric" ? "numeric" : "categorical"]);
}

function modesFor(slot, field) {
  const spec = state.manifest.charts[slot.chart];
  if (spec.modes.length) return spec.modes;
  return state.manifest.fields[field]?.kind === "numeric" && !["joint", "activity_matrix", "phenotype_matrix"].includes(slot.chart)
    ? ["Median / IQR", "Histogram"] : [];
}

function effectiveField(slot) {
  const spec = state.manifest.charts[slot.chart];
  const fallback = slot.chart === "lab_category" ? "anti_ro_ssa" : "complement_c4";
  if (spec.scope !== "lab") return slot.field || spec.fields[0];
  if (slot.chart === "crosswalk") return undefined;
  const fields = fieldsFor(slot);
  return slot.field || (fields.includes(fallback) ? fallback : fields[0] || fallback);
}

function modifySlots() {
  $("preset").value = "custom";
  update();
}

function renderSlots() {
  const activeIds = state.slots.map(slot => slot.id);
  for (const [id, item] of cards) {
    if (!activeIds.includes(id)) {
      purge(item.graph);
      item.card.remove();
      cards.delete(id);
    }
  }
  $("slot-count").textContent = state.slots.length + " of 10 plots · Inspect a mark to apply a filter";
  $("add-plot").disabled = state.slots.length >= 10;
  state.slots.forEach((slot, index) => {
    if (!cards.has(slot.id)) {
      const card = create("article", null, "slot");
      const head = create("div", null, "slot-head");
      const controls = create("div", null, "slot-tools");
      const graph = create("div", null, "graph");
      const note = create("p", "Loading aggregates…", "panel-note");
      const caption = create("p", null, "caption");
      const alternative = create("details", null, "mark-list");
      card.append(head, controls, note, graph, caption, alternative);
      cards.set(slot.id, {card, head, controls, graph, note, caption, alternative});
    }
    const item = cards.get(slot.id);
    item.card.dataset.chart = slot.chart;
    item.card.classList.toggle("focused", state.focus === slot.id);
    const spec = state.manifest.charts[slot.chart];
    const field = effectiveField(slot);
    const selectable = !["joint", "activity_matrix", "phenotype_matrix"].includes(slot.chart);
    const title = spec.title + (selectable && field ? " · " + fieldTitle(field) : "");
    const titleNode = create("h3", title);
    const focus = button(state.focus === slot.id ? "Restore size" : "Maximize", () => {
      state.focus = state.focus === slot.id ? null : slot.id;
      item.card.classList.toggle("focused", state.focus === slot.id);
      renderSlots();
      repackCharts();
      item.card.scrollIntoView({block: "nearest"});
    });
    item.head.replaceChildren(titleNode, focus);
    const choices = fieldsFor(slot);
    const controls = [];
    if (selectable && choices.length > 1) {
      const select = create("select");
      select.setAttribute("aria-label", "Variable for " + spec.title);
      const options = unique([field, ...choices]).filter(Boolean);
      select.replaceChildren(...options.map(id => {
        const unavailable = state.manifest.fields[id]?.available === false || !choices.includes(id);
        return option(id, fieldTitle(id) + (unavailable ? " · unavailable" : ""), unavailable && id !== field);
      }));
      select.value = field;
      select.disabled = Boolean(slot.pinned);
      select.onchange = () => { slot.field = select.value; delete slot.mode; modifySlots(); };
      controls.push(select);
    }
    const modes = modesFor(slot, field);
    if (modes.length) {
      const select = create("select");
      select.setAttribute("aria-label", "Chart mode for " + spec.title);
      select.replaceChildren(...modes.map(mode => option(mode, mode)));
      select.value = slot.mode || modes[0];
      select.disabled = Boolean(slot.pinned);
      select.onchange = () => {slot.mode = select.value; modifySlots();};
      controls.push(select);
    }
    const replace = button("Replace", () => pick(slot.id));
    const remove = button("Remove", () => {
      state.slots = state.slots.filter(item => item.id !== slot.id);
      modifySlots();
    });
    replace.disabled = Boolean(slot.pinned);
    remove.disabled = Boolean(slot.pinned) || state.slots.length === 1;
    const pin = button(slot.pinned ? "Unpin" : "Pin", () => {slot.pinned = !slot.pinned; renderSlots();});
    pin.setAttribute("aria-pressed", String(Boolean(slot.pinned)));
    const move = (label, shift) => {
      const control = button(label, () => {
        const neighbor = index + shift;
        [state.slots[index], state.slots[neighbor]] = [state.slots[neighbor], state.slots[index]];
        $("preset").value = "custom";
        renderSlots();
      });
      control.disabled = index + shift < 0 || index + shift >= state.slots.length;
      return control;
    };
    item.controls.replaceChildren(...controls, replace, move("Move earlier", -1), move("Move later", 1), pin, remove);
    if ($("slots").children[index] !== item.card) $("slots").insertBefore(item.card, $("slots").children[index] || null);
  });
}

function matchingChart(field) {
  return Object.entries(state.manifest.charts).find(([id, chart]) => !["joint", "activity_matrix", "phenotype_matrix", "overlap"].includes(id)
    && chart.scope === "baseline" && chart.fields.includes(field))?.[0];
}

function pick(slotId = null, field = null) {
  state.editing = {slotId, field};
  $("plot-search").value = field ? fieldTitle(field) : "";
  $("picker-title").textContent = slotId ? "Replace plot" : "Choose a plot";
  pickerResults();
  if ($("inspector").open) $("inspector").close();
  $("plot-picker").showModal();
  $("plot-search").focus();
}

function pickerResults() {
  const needle = $("plot-search").value.trim().toLowerCase();
  const {slotId, field} = state.editing;
  const entries = Object.entries(state.manifest.charts).filter(([id, chart]) =>
    [id, chart.title, ...chart.fields.flatMap(name => [name, fieldTitle(name)])].some(name => name.toLowerCase().includes(needle)));
  $("plot-options").replaceChildren(...entries.map(([id, chart]) => button(chart.title, () => {
    const value = newSlot({chart: id, ...(field && chart.fields.includes(field) ? {field} : {})});
    if (slotId) {
      state.slots = state.slots.map(slot => slot.id === slotId ? value : slot);
    } else if (state.slots.length < 10) state.slots.push(value);
    $("plot-picker").close();
    if (state.page === "table") setPage("explore", false);
    $("preset").value = "custom";
    update();
  })));
  if (!entries.length) $("plot-options").append(create("p", "No matching plots.", "muted"));
}

function coverageText(info) {
  if (!info) return "";
  return `Selected N=${info.selected} · observed n=${info.observed} · evaluable n=${info.valid} · missing ${info.missing} · invalid ${info.invalid}`;
}

function dataTable(columns, rows) {
  const table = create("table");
  const header = create("thead");
  const heading = create("tr");
  heading.append(...columns.map(value => {
    const th = create("th");
    th.scope = "col";
    th.append(value instanceof Node ? value : document.createTextNode(value));
    return th;
  }));
  header.append(heading);
  const body = create("tbody");
  for (const row of rows) {
    const tr = create("tr");
    for (const value of row) {
      const td = create("td");
      td.append(value instanceof Node ? value : document.createTextNode(display(value)));
      tr.append(td);
    }
    body.append(tr);
  }
  table.append(header, body);
  const scroller = create("div", null, "scroll");
  scroller.append(table);
  return scroller;
}

function inspectorActions(point, plot) {
  const actions = [];
  if (point.filter) actions.push(button("Filter cohort", () => commitFilter(point.filter), "primary"));
  const field = point.field || (plot?.source.startsWith("Step 11") ? plot.field : null);
  if (field && state.manifest.fields[field]?.available && matchingChart(field)) {
    actions.push(button(state.slots.length < 10 ? "Add related plot" : "Replace a plot", () => {
      if (state.slots.length < 10) pick(null, field);
      else {
        const options = state.slots.filter(slot => !slot.pinned);
        $("inspect-actions").replaceChildren(...options.map(slot => button(
          state.manifest.charts[slot.chart].title, () => pick(slot.id, field))));
        if (!options.length) $("inspect-actions").append(create("p", "Unpin a plot to replace its configuration."));
      }
    }));
  }
  return actions;
}

async function inspect(point, plot = null) {
  const inspection = ++state.inspection;
  const field = point.field || (plot?.source.startsWith("Step 11") ? plot.field : null);
  const meta = state.manifest.fields[field];
  const title = point.label || (field ? fieldTitle(field) : "Aggregate details");
  $("inspect-title").textContent = title;
  const lines = [];
  if (point.group) lines.push((state.manifest.histories[point.group] ? "History " : "") + point.group +
    (state.manifest.histories[point.group] ? " · " + state.manifest.histories[point.group] : ""));
  if (Object.hasOwn(point, "value")) lines.push("Estimate " + display(point.value) +
    (point.denominator == null ? "" : " · denominator " + display(point.denominator)) +
    (point.event == null ? "" : " · events " + display(point.event)));
  if (point.low != null && point.high != null) lines.push((plot?.interval || "IQR") + " · " + display(point.low) + "–" + display(point.high));
  if (point.n_numeric != null) lines.push("Numeric patients " + point.n_numeric + " · history-group N " + point.history_n);
  if (point.statuses) lines.push(...Object.entries(point.statuses).map(([status, count]) => status + " · " + count));
  if (point.coverage || plot?.coverage) lines.push(coverageText(point.coverage || plot.coverage));
  const statistics = point.coverage || plot?.coverage;
  if (statistics?.mean != null) lines.push("Mean " + display(statistics.mean) + " · sample SD " + display(statistics.sd));
  if (point.matched_baseline != null) lines.push("Matched baseline " + point.matched_baseline + " · unmatched " + point.unmatched_baseline);
  if (plot) lines.push(plot.source + " · " + plot.scope.replaceAll("_", " ") + (plot.unit ? " · " + plot.unit : ""));
  if (point.filter?.scope && point.filter.scope !== "baseline") lines.push(state.manifest.linked_modules.includes(point.filter.scope)
    ? "Filtering uses observed history and can restrict linked baseline views."
    : "This filter acts within the native source.");
  if (meta) lines.push(meta.available ? meta.definition : "This field is absent in the validated Step 11 release.");
  $("inspect-content").replaceChildren(...lines.filter(Boolean).map(line => create("p", line)));
  $("inspect-actions").replaceChildren(...inspectorActions(point, plot));
  if (!$("inspector").open) $("inspector").showModal();
  const revision = state.revision;
  if (point.filter?.op === "lab_visit" && plot?.chart_id === "lab_numeric" && plot?.status === "ok") {
    const low = create("input");
    const high = create("input");
    for (const [input, label] of [[low, "Minimum numeric value"], [high, "Maximum numeric value"]]) {
      input.type = "number";
      input.step = "any";
      input.placeholder = label;
      input.setAttribute("aria-label", label);
    }
    $("inspect-actions").append(low, high, button("Filter valid numeric range", () => {
      if (low.value && high.value && +low.value <= +high.value) commitFilter(
        {...point.filter, op: "lab_range", bounds: [+low.value, +high.value, true]});
    }));
  }
  if (meta?.available) {
    if (!point.filter && meta.kind !== "numeric" && meta.levels?.length) {
      const choose = create("select");
      choose.multiple = true;
      choose.setAttribute("aria-label", "Choose observed categories");
      choose.size = Math.min(5, meta.levels.length);
      choose.replaceChildren(...meta.levels.map(level => option(level, level)));
      $("inspect-actions").prepend(choose, button("Filter chosen categories", () => {
        const values = [...choose.selectedOptions].map(item => item.value);
        if (values.length) commitFilter({scope: "baseline", field, op: "in", values});
      }));
    }
    if (!point.filter && meta.kind === "numeric") {
      const low = create("input");
      const high = create("input");
      for (const [input, label] of [[low, "Minimum"], [high, "Maximum"]]) {
        input.type = "number";
        input.step = "any";
        input.placeholder = label;
        input.setAttribute("aria-label", label);
      }
      $("inspect-actions").prepend(low, high, button("Filter inclusive range", () => {
        if (low.value && high.value && +low.value <= +high.value) commitFilter(
          {scope: "baseline", field, op: "range", bounds: [+low.value, +high.value, true]});
      }));
    }
    try {
      const result = await call("inspect", {field, filters: state.filters});
      if (state.revision !== revision || state.inspection !== inspection || !$("inspector").open) return;
      $("inspect-content").append(create("h3", "Coverage by baseline population"),
        dataTable(["Group", "Selected", "Observed", "Evaluable", "Missing", "Invalid", "Median / Positive n"],
          result.groups.map(item => {
            const n = item.coverage || item;
            return [item.group, n.selected, n.observed, n.valid, n.missing, n.invalid,
              n.median ?? n.counts?.Positive ?? null];
          })));
    } catch (error) {
      if ($("inspector").open && state.revision === revision && state.inspection === inspection) $("inspect-content").append(create("p", error.message));
    }
  }
}

function brush(plot, items) {
  if (!items.length) {
    if (state.brushSlot === plot.slot_id && $("inspector").open) $("inspector").close();
    state.brushSlot = null;
    return;
  }
  const first = items[0].filter;
  let filter = first;
  if (first.op === "rectangles") {
    filter = {...first, boxes: items.flatMap(item => item.filter.boxes).slice(0, 36)};
  } else if (first.op === "range") {
    const ranges = items.map(item => item.filter.bounds).sort((a, b) => a[0] - b[0]);
    filter = {...first, bounds: [ranges[0][0], ranges.at(-1)[1], ranges.at(-1)[2]]};
  } else if (items.length !== 1) {
    return;
  }
  state.brushSlot = plot.slot_id;
  inspect({label: filterTitle(filter), field: plot.field, filter}, plot);
}

async function draw(plot, revision) {
  const item = cards.get(plot.slot_id);
  if (!item) return;
  const {graph, note, caption, alternative} = item;
  item.plot = plot;
  plot.interactionRevision = revision;
  const points = plot.data || [];
  const entirelyMissing = !points.length || (plot.coverage?.valid === 0 && !["coverage", "line"].includes(plot.type)) ||
    (plot.type === "lab_numeric" && points.every(point => point.value == null));
  const message = plot.reason || (plot.n_selected === 0 ? "No patients match the active filters." :
    entirelyMissing ? "No evaluable observations in this selection." : "");
  note.textContent = message;
  note.hidden = !message;
  const source = plot.scope ? plot.source + " · " + plot.scope.replaceAll("_", " ") : plot.source;
  const denominators = plot.n_native == null ? "" : `Selected patients ${plot.n_selected} / ${plot.n_native} native` +
    (plot.scope === "matched_baseline_subset" ? ` · matched ${plot.n_matched} · unmatched ${plot.n_unmatched}` : "");
  caption.textContent = [source, plot.unit, denominators, coverageText(plot.coverage),
    plot.historical ? "Selected by observed history" : null, plot.independent ? "Independent native cohort" : null,
    plot.note, plot.interval, plot.analyte_n == null ? null : "Analyte cohort N=" + plot.analyte_n, plot.type === "coverage" ? "Coverage colors: ≥90% navy · 60–<90% blue · <60% amber" : null,
    plot.chart_id === "retention" ? "Landmarks use all eligible patients, including unknown duration." : null,
    plot.matched_baseline == null ? null : `Matched baseline ${plot.matched_baseline} · unmatched ${plot.unmatched_baseline}`,
    plot.chart_id === "timeline" ? "Dated episodes with a verified visit number. Counts are per episode." : null,
    ["activity", "activity_matrix", "pro", "joint"].includes(plot.chart_id) ?
      "ESSDAI and ESSPRI define the baseline populations." : null,
    plot.type?.startsWith("lab_") ? "A: class 1 history · B: ever class 2 · C: class 4 only" : null
  ].filter(Boolean).join(" · ");
  const open = alternative.open;
  const selectPoint = point => {state.brushSlot = null; inspect(point, plot);};
  const all = [...(plot.thresholds || []), ...points];
  alternative.hidden = !all.length;
  alternative.replaceChildren(create("summary", plot.type === "matrix" ? "Estimates and denominators" : "Inspect data and thresholds"));
  alternative.ontoggle = () => {
    if (alternative.open && !alternative.querySelector("table")) {
      alternative.append(dataTable(["Measure", "Group / visit", "Estimate", "N", "Interval"],
        all.map(point => [button(point.label, () => selectPoint(point)), [point.group, point.visit].filter(Boolean).join(" / "),
          point.value, point.denominator, point.low == null || point.high == null ? null : display(point.low) + "–" + display(point.high)])));
    }
  };
  alternative.open = open || plot.type === "matrix";
  if (alternative.open) alternative.ontoggle();
  if (message && entirelyMissing) { purge(graph); graph.hidden = true; }
  else await renderPlot(graph, plot, selectPoint, items => brush(plot, items), () => state.revision === revision);
}

function renderTable() {
  const result = state.table;
  if (!result) return;
  $("table-title").textContent = result.title;
  const needle = $("table-search").value.trim().toLowerCase();
  const rows = result.rows.filter(row => Object.values(row.cells).some(value => String(value ?? "").toLowerCase().includes(needle)));
  const sections = unique(rows.map(row => row.cells.Section || "Follow-up indicators"));
  const previous = new Set([...$("table-content").querySelectorAll("details[open]")].map(node => node.dataset.section));
  const initialized = $("table-content").querySelector("details");
  const columns = result.columns.filter(col => col !== "Section");
  $("table-content").replaceChildren(...sections.map((section, index) => {
    const details = create("details");
    details.dataset.section = section;
    details.open = initialized ? previous.has(section) || Boolean(needle) : index < 2;
    const subset = rows.filter(row => (row.cells.Section || "Follow-up indicators") === section);
    const sort = state.sort;
    if (sort) subset.sort((a, b) => sort.direction * String(a.cells[sort.key] ?? "").localeCompare(
      String(b.cells[sort.key] ?? ""), "en", {numeric: true}));
    const headings = columns.map(key => button(key + (sort?.key === key ? (sort.direction === 1 ? " ↑" : " ↓") : ""), () => {
      state.sort = {key, direction: sort?.key === key ? -sort.direction : 1};
      renderTable();
    }));
    details.append(create("summary", section), dataTable(headings, subset.map(row => columns.map(key => {
      const value = row.cells[key];
      if (key === "Variable" && row.field) return button(value, () => inspect({
        field: row.field, label: value, coverage: row.coverage,
        ...(row.level ? {filter: {scope: "baseline", field: row.field, op: "in", values: [row.level]}} : {})
      }));
      if (state.manifest.fields.pop_status.levels.includes(key) && value != null) return button(value, () =>
        inspect({label: key + " · " + row.cells.Variable, value, field: row.field,
          filter: {scope: "baseline", field: "pop_status", op: "in", values: [key]}}));
      return value;
    }))));
    return details;
  }));
  if (!sections.length) $("table-content").append(create("p", "No summary rows match your search.", "panel-note"));
}

let resizeFrame;
function repackCharts() {
  cancelAnimationFrame(resizeFrame);
  resizeFrame = requestAnimationFrame(() => {
    const revision = state.revision;
    for (const item of cards.values()) {
      if (!item.graph.hidden && item.plot?.interactionRevision === revision) {
        draw(item.plot, revision);
      }
    }
  });
}

window.addEventListener("resize", repackCharts);

async function update() {
  const revision = ++state.revision;
  state.controller?.abort();
  const controller = new AbortController();
  state.controller = controller;
  updateFilters();
  renderSlots();
  $("workspace").setAttribute("aria-busy", "true");
  const payload = {filters: state.filters, revision};
  const current = () => revision === state.revision && !controller.signal.aborted;
  const chartRequest = state.page === "table" ? Promise.resolve() : call("query", {...payload,
    slots: state.slots.map(slot => ({id: slot.id, chart: slot.chart, field: effectiveField(slot), mode: slot.mode}))
  }, controller.signal).then(async result => {
    if (!current() || result.request_revision !== revision || result.release !== state.manifest.release) return;
    $("selection-count").textContent = `${result.n_selected} / ${result.n_overall} baseline patients selected`;
    await Promise.all(result.plots.map(plot => draw(plot, revision)));
  }).catch(error => {
    if (!current()) return;
    for (const item of cards.values()) {
      purge(item.graph);
      item.graph.hidden = true;
      item.note.hidden = false;
      item.note.textContent = error.message;
    }
  });
  const tableRequest = call("table", {...payload, view: $("table-view").value}, controller.signal).then(result => {
    if (!current() || result.release !== state.manifest.release) return;
    state.table = result;
    renderTable();
    if (state.page === "table") $("selection-count").textContent = `${result.n_selected ?? result.n_native} / ${result.n_native} baseline patients selected`;
  }).catch(error => {
    if (current()) $("table-content").replaceChildren(create("p", error.message, "panel-note"));
  });
  await Promise.all([chartRequest, tableRequest]);
  if (current()) $("workspace").setAttribute("aria-busy", "false");
}

function restoredLayout() {
  try {
    const stored = JSON.parse(localStorage.getItem("sjd-report-layout-v1"));
    if (!Array.isArray(stored) || stored.length < 1 || stored.length > 10) return null;
    const slots = stored.filter(slot => slot && typeof slot.chart === "string" && state.manifest.charts[slot.chart]);
    return slots.length > 0 ? slots.map(slot => newSlot({
      chart: slot.chart,
      ...(typeof slot.field === "string" && fieldsFor(slot).includes(slot.field) ? {field: slot.field} : {}),
      ...(modesFor(slot, effectiveField(slot)).includes(slot.mode) ? {mode: slot.mode} : {}),
      pinned: Boolean(slot.pinned)
    })) : null;
  } catch {
    return null;
  }
}

async function initialize({refresh = false} = {}) {
  const old = state.manifest?.release;
  const result = await call("manifest");
  state.manifest = result;
  $("shell").hidden = !result.release;
  $("export").disabled = !result.release;
  $("present").disabled = !result.release;
  $("reset").disabled = !result.release;
  $("status").textContent = result.status === "ready" ? "Validated" : result.status === "stale" ? "Stale release" : "Blocked";
  $("status").classList.toggle("warn", result.status !== "ready");
  $("release").textContent = result.release ? `Release ${result.release.slice(0, 12)} · N=${result.kpis.patients}` : "";
  if (result.status !== "ready") showNotice(result.message);
  else if (refresh && old && old !== result.release) showNotice("New release validated. Cohort filters have been cleared.");
  else showNotice(null);
  if (!result.release) return;
  if (old !== result.release) {
    state.filters = [];
    state.slots = restoredLayout() || result.presets.baseline.map(newSlot);
    sidebar();
    renderKpis();
    renderQC();
  }
  $("table-view").querySelector('option[value="followup"]').disabled = result.modules.followup !== "ready";
  setPage(state.page, false);
}

$("navigation").addEventListener("click", event => {
  if (event.target.dataset.page && state.manifest?.release) setPage(event.target.dataset.page);
});
$("field-search").addEventListener("input", catalog);
$("block-filter").addEventListener("change", catalog);
$("reset").onclick = () => {state.filters = []; showNotice(null); update();};
$("refresh").onclick = async () => {
  $("refresh").disabled = true;
  try {
    await call("refresh", {});
  } catch (error) {
    showNotice(error.message);
  }
  try {
    await initialize({refresh: true});
  } catch (error) {
    showNotice(error.message);
  } finally {
    $("refresh").disabled = false;
  }
};
$("add-plot").onclick = () => pick();
$("close-inspector").onclick = () => $("inspector").close();
$("close-picker").onclick = () => $("plot-picker").close();
$("plot-search").addEventListener("input", pickerResults);
$("table-search").addEventListener("input", renderTable);
$("table-view").onchange = () => {state.sort = null; update();};
$("preset").onchange = () => {if ($("preset").value !== "custom") { setPreset($("preset").value); update(); }};
$("save-layout").onclick = () => {
  try {
    const stored = state.slots.map(({chart, field, mode, pinned}) => ({chart, field, mode, pinned}));
    localStorage.setItem("sjd-report-layout-v1", JSON.stringify(stored));
    showNotice("Plot layout saved in this browser.");
  } catch {
    showNotice("This browser could not save the layout.");
  }
};
$("present").onclick = () => {
  if (state.page === "table") setPage("explore", false);
  const enabled = document.body.classList.toggle("present");
  $("present").setAttribute("aria-pressed", String(enabled));
  $("present").textContent = enabled ? "Exit presentation" : "Present";
  repackCharts();
};
$("export").onclick = async () => {
  try {
    const blob = await call("export", {filters: state.filters, view: $("table-view").value});
    const url = URL.createObjectURL(blob);
    const anchor = create("a");
    anchor.href = url;
    anchor.download = "sjd-" + $("table-view").value + "-" + state.manifest.release.slice(0, 12) + ".csv";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) {
    showNotice(error.message);
  }
};
$("toggle-episode").onclick = () => {
  const show = $("toggle-episode").getAttribute("aria-pressed") !== "true";
  $("toggle-episode").setAttribute("aria-pressed", String(show));
  $("toggle-episode").textContent = show ? "Show clinical episodes" : "Show illustrative raw dates";
  episodeDiagram(show);
};
function episodeDiagram(raw) {
  const labels = raw ? ["Day 1 · clinical encounter", "Day 6 · assessment", "Day 7 · assessment", "Day 9 · research-only activity"] :
    ["Day 0 · official baseline episode", "Assessment window · harmonized upstream", "Subsequent clinical episodes"];
  $("episode-diagram").replaceChildren(...labels.map(label => create("span", label)));
}
episodeDiagram(false);
const mobile = matchMedia("(max-width: 760px)");
function fitSidebar() {
  $("sidebar").querySelector("details").open = !mobile.matches;
}
mobile.addEventListener("change", fitSidebar);
fitSidebar();
initialize().catch(() => showNotice("The local report service could not be reached."));
