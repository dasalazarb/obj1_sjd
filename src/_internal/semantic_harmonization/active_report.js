/* Self-contained interaction for the active audit; no network or external libraries. */
(() => {
  "use strict";
  const search = document.getElementById("search");
  const changes = document.getElementById("changes");
  const recoveryVariable = document.getElementById("recovery-variable");
  const recoveryTransition = document.getElementById("recovery-transition");
  const sections = [...document.querySelectorAll(".stage")];
  const tables = [...document.querySelectorAll("table[data-kind]")];
  const collator = new Intl.Collator("en", {numeric: true, sensitivity: "base"});
  const fmt = new Intl.NumberFormat("en");
  const states = new Map(sections.map(section => [section, {
    variable: section.querySelector(".variable-select"),
    outcome: section.querySelector(".outcome-select"),
    status: section.querySelector(".selection-status"),
    pairs: section.querySelector(".value-details"),
  }]));
  // Cache text and typed sort keys once; sorting does not mutate the original values.
  const records = new Map(tables.map(table => [table,
    [...table.tBodies[0].rows].map((row, index) => ({
      row, index, search: row.textContent.toLowerCase(),
      variable: row.dataset.variable, outcome: row.dataset.outcome, transition: row.dataset.transition,
      keys: [...row.cells].map(cell => JSON.parse(cell.dataset.sort)),
    }))
  ]));
  function matchesOutcome(value, wanted) {
    return wanted === "all" || (wanted === "differences" ? value !== "unchanged" : value === wanted);
  }
  function apply() {
    const q = search.value.trim().toLowerCase();
    for (const table of tables) {
      const state = states.get(table.closest(".stage"));
      const kind = table.dataset.kind;
      let count = 0;
      for (const record of records.get(table)) {
        const {row, variable, outcome} = record;
        const selected = !!state?.variable.value && variable === state.variable.value;
        const variableMatch = !state?.variable.value || kind === "heat" || selected;
        const resultMatch = kind !== "pairs" ||
          (matchesOutcome(outcome, state.outcome.value) && (!changes.checked || outcome !== "unchanged"));
        const recoveryMatch = !kind.startsWith("recovery-") ||
          ((!recoveryVariable.value || recoveryVariable.value === variable) &&
           (kind === "recovery-summary" || recoveryTransition.value === "all" ||
             (recoveryTransition.value === "differences" ? !record.transition.startsWith("unchanged_") :
              record.transition === recoveryTransition.value)) &&
           (kind === "recovery-summary" || !changes.checked || !record.transition.startsWith("unchanged_")));
        row.hidden = !(variableMatch && resultMatch && recoveryMatch && (!q || record.search.includes(q)));
        row.classList.toggle("is-selected", selected);
        if (!row.hidden) count++;
      }
      const label = table.closest(".table-wrap").querySelector(".table-count");
      label.textContent = count ? fmt.format(count) + " of " + fmt.format(records.get(table).length) + " rows" : "No matching rows";
      if (kind === "pairs" && q && count) state.pairs.open = true;
    }
    for (const element of document.querySelectorAll("[data-recovery-variable], [data-recovery-transition]")) {
      element.setAttribute("aria-pressed", String(element.dataset.recoveryVariable !== undefined ?
        element.dataset.recoveryVariable === recoveryVariable.value : element.dataset.recoveryTransition === recoveryTransition.value));
    }
    for (const [section, state] of states) {
      const variable = state.variable.value;
      const result = state.outcome.selectedOptions[0].textContent;
      const pairs = records.get(state.pairs.querySelector("table")) || [];
      const visible = pairs.filter(r => !r.row.hidden);
      const cells = visible.reduce((sum, r) => sum + r.keys[4], 0);
      state.status.textContent = (variable || "All variables") + " · " + result +
        " · " + fmt.format(visible.length) + " value pairs / " + fmt.format(cells) + " cells" +
        (changes.checked ? " · global changes filter on" : "");
      for (const element of section.querySelectorAll("[data-pick-variable]")) {
        element.setAttribute("aria-pressed", String(!!variable && element.dataset.pickVariable === variable));
      }
      section.querySelector(".clear-selection").disabled = !variable && state.outcome.value === "all";
    }
  }
  function selectVariable(section, variable) {
    const state = states.get(section);
    if (!state) return;
    state.variable.value = variable;
    state.outcome.value = variable ? "differences" : "all";
    state.pairs.open = true;
    apply();
  }
  for (const [section, state] of states) {
    state.variable.addEventListener("change", () => selectVariable(section, state.variable.value));
    state.outcome.addEventListener("change", () => {state.pairs.open = true; apply();});
    section.querySelector(".clear-selection").addEventListener("click", () => {
      state.variable.value = ""; state.outcome.value = "all"; apply();
    });
  }
  function activate(element) {
    if (element.dataset.recoveryVariable !== undefined) {
      recoveryVariable.value = element.dataset.recoveryVariable;
      recoveryTransition.value = "differences"; apply();
    } else if (element.dataset.recoveryTransition !== undefined) {
      recoveryTransition.value = element.dataset.recoveryTransition; apply();
    } else if (element.dataset.pickVariable !== undefined) {
      const section = element.closest(".stage");
      selectVariable(section, element.dataset.pickVariable);
    } else if (element.dataset.flowStage) {
      const section = document.getElementById(element.dataset.flowStage);
      const state = states.get(section);
      if (!state) return;
      state.variable.value = "";
      state.outcome.value = element.dataset.flowOutcome;
      state.pairs.open = true;
      apply();
      section.scrollIntoView({block:"start"});
    }
  }
  document.addEventListener("click", event => {
    const element = event.target.closest("[data-pick-variable], [data-flow-stage], [data-recovery-variable], [data-recovery-transition]");
    if (element) activate(element);
  });
  document.addEventListener("keydown", event => {
    // Native HTML buttons already dispatch clicks on Enter/Space.
    const element = event.target.closest("svg [role='button']");
    if (element && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault(); activate(element);
    }
  });
  function rank(v) {
    return typeof v === "number" ? 0 : typeof v === "boolean" ? 1 : typeof v === "string" ? 2 : 3;
  }
  function compare(a, b, direction) {
    // Missing data remains last in both directions.
    if (a === null || b === null) return a === b ? 0 : a === null ? 1 : -1;
    const ra = rank(a), rb = rank(b);
    let c = ra - rb;
    if (!c) {
      if (ra === 0 || ra === 1) c = Number(a) - Number(b);
      else c = collator.compare(ra === 2 ? a : JSON.stringify(a), rb === 2 ? b : JSON.stringify(b));
    }
    return direction * c;
  }
  for (const table of tables) {
    const headers = [...table.tHead.rows[0].cells];
    headers.forEach((header, column) => {
      header.querySelector("button").addEventListener("click", () => {
        const direction = header.getAttribute("aria-sort") === "ascending" ? -1 : 1;
        for (const h of headers) {
          h.setAttribute("aria-sort", "none");
          h.querySelector(".sort-mark").textContent = "↕";
        }
        header.setAttribute("aria-sort", direction === 1 ? "ascending" : "descending");
        header.querySelector(".sort-mark").textContent = direction === 1 ? "↑" : "↓";
        const ordered = [...records.get(table)].sort((a,b) =>
          compare(a.keys[column], b.keys[column], direction) || a.index - b.index);
        const fragment = document.createDocumentFragment();
        for (const record of ordered) fragment.append(record.row);
        table.tBodies[0].append(fragment);
      });
    });
  }
  recoveryVariable.addEventListener("change", apply);
  recoveryTransition.addEventListener("change", apply);
  document.getElementById("recovery-reset").addEventListener("click", () => {
    recoveryVariable.value = ""; recoveryTransition.value = "all"; apply();
  });
  search.addEventListener("input", apply);
  changes.addEventListener("change", apply);
  document.getElementById("reset-all").addEventListener("click", () => {
    search.value = ""; changes.checked = false;
    recoveryVariable.value = ""; recoveryTransition.value = "all";
    for (const state of states.values()) {state.variable.value = ""; state.outcome.value = "all";}
    apply();
  });
  apply();
})();
