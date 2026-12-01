const teal = "#007f86";
const ink = "#162b3a";
const muted = "#516476";
const pop = {Overall: "#173653", Pop1: "#a44755", Pop2: "#a46c12", Pop3: "#287c85", Unclassifiable: "#657485"};
const history = {A: "#0072b2", B: "#b34a11", C: "#007a62"};
const palette = ["#26658a", "#9f571b", "#078177", "#72578b", "#a74b61", "#63713e"];
export const display = value => value == null ? "NA" : typeof value === "number" ? new Intl.NumberFormat("en", {maximumFractionDigits: 2}).format(value) : String(value);
const safe = value => String(value ?? "").replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[char]);
const unique = values => [...new Set(values)];
const coverageColor = value => value == null ? "#cbd5e1" : value >= 90 ? "#173653" : value >= 60 ? "#3274a1" : "#b67516";
const hover = point => `${safe(point.label)}${point.group ? " · " + safe(point.group) : ""}<br>${safe(display(point.value))}` +
  (point.denominator == null ? "" : ` · N=${point.denominator}`) +
  (point.n_numeric == null ? "" : ` · numeric n=${point.n_numeric}`) + "<extra></extra>";
const series = (items, props) => ({...props, customdata: items, hovertemplate: items.map(hover)});
const axis = extra => ({gridcolor: "#e2e8f0", zerolinecolor: "#cbd5df", automargin: true, ...extra});

export function purge(node) {
  if (node?.data) Plotly.purge(node);
}

export async function renderPlot(node, plot, onMark, onBrush, current) {
  if (plot.status !== "ok" || !plot.data?.length || plot.type === "matrix") {
    purge(node);
    node.hidden = true;
    return;
  }
  node.hidden = false;
  const points = plot.data;
  const width = node.clientWidth;
  const narrow = width < 435;
  const layout = {
    width, height: 270, margin: {l: 48, r: 15, t: 22, b: 53}, font: {size: 12, color: ink},
    paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: false,
    xaxis: axis({}), yaxis: axis({}), hoverlabel: {font: {size: 13}},
    clickmode: "event", dragmode: (plot.type === "histogram" || plot.chart_id === "joint") ? "select" : "zoom",
    uirevision: [plot.chart_id, plot.field, plot.scope, plot.n_selected, plot.interactionRevision].join("/")
  };
  let traces = [];
  if (plot.type === "histogram" || plot.type === "line") {
    const across = item => item.map(p => p.label);
    const reference = points.map(p => p.reference);
    const hasReference = plot.n_selected !== plot.n_native;
    const trace = plot.type === "line" ? {type: "scatter", mode: "lines+markers"} : {type: "bar"};
    if (hasReference) traces.push({...trace, x: across(points), y: reference, name: "Native reference",
      marker: {color: "#b8cbd5"}, hovertemplate: "%{y}<extra>Native reference</extra>"});
    traces.push(series(points, {...trace, name: "Selected", x: across(points), y: points.map(p => p.value),
      marker: {color: teal}, line: {color: teal}}));
    layout.showlegend = hasReference;
    layout.legend = {orientation: "h", y: 1.14};
    layout.barmode = "overlay";
    layout.xaxis.type = "category";
    layout.xaxis.tickangle = narrow ? -40 : -25;
    layout.yaxis.rangemode = "tozero";
  } else if (["bars", "coverage"].includes(plot.type)) {
    const chosen = plot.type === "coverage" ? points.slice(0, 12) : points.slice(0, 30);
    const names = chosen.map(item => safe(item.label));
    traces = [series(chosen, {type: "bar", orientation: "h", y: names, x: chosen.map(p => p.value),
      marker: {color: chosen.map(p => plot.type === "coverage" ? coverageColor(p.value) : pop[p.label] || teal)}})];
    if (plot.type === "bars" && chosen.some(p => p.reference != null) && plot.n_selected !== plot.n_native) {
      traces.unshift({type: "bar", orientation: "h", y: names, x: chosen.map(p => p.reference),
        name: "Native reference", marker: {color: "#c9d9df"}, hovertemplate: "%{x}<extra>Native reference</extra>"});
      traces[1].name = "Selected";
      layout.barmode = "overlay";
      layout.showlegend = true;
      layout.legend = {orientation: "h", y: 1.14};
    }
    layout.height = Math.max(215, 70 + chosen.length * 21);
    layout.yaxis.autorange = "reversed";
    layout.margin.l = Math.min(narrow ? 125 : 198, Math.max(80, ...names.map(name => name.length * 5.1)));
    layout.yaxis.ticktext = chosen.map(p => safe(p.label.length > (narrow ? 18 : 30) ? p.label.slice(0, narrow ? 17 : 29) + "…" : p.label));
    layout.yaxis.tickvals = names;
    layout.yaxis.tickmode = "array";
    layout.xaxis.rangemode = "tozero";
    if (plot.type === "coverage") layout.xaxis.range = [0, 100];
  } else if (plot.type === "interval") {
    traces = [series(points, {type: "scatter", mode: "markers", x: points.map(p => p.value), y: points.map(p => p.group),
      marker: {color: points.map(p => pop[p.group]), size: 11, symbol: [0, 1, 2, 3, 4]},
      error_x: {type: "data", symmetric: false, array: points.map(p => p.high == null ? null : p.high - p.value),
        arrayminus: points.map(p => p.low == null ? null : p.value - p.low), thickness: 2}})];
    if (points.some(p => p.reference != null)) {
      traces.unshift({type: "scatter", mode: "markers", x: points.map(p => p.reference), y: points.map(p => p.group),
        name: "Native median", marker: {color: "#b8cbd5", size: 18, symbol: "circle-open"},
        hovertemplate: "%{x}<extra>Native median</extra>"});
      traces[1].name = "Selected median";
      layout.showlegend = true;
      layout.legend = {orientation: "h", y: 1.14};
    }
    layout.yaxis.autorange = "reversed";
  } else if (plot.type === "stack") {
    traces = unique(points.map(p => p.label)).map((level, index) => {
      const selected = points.filter(p => p.label === level);
      return series(selected, {name: safe(level), type: "bar", x: selected.map(p => p.group),
        y: selected.map(p => p.value), marker: {color: palette[index % palette.length], pattern: {shape: ["", "/", "x", "."][index % 4]}}});
    });
    layout.showlegend = true;
    layout.barmode = "stack";
    layout.legend = {orientation: "h", y: -0.16};
  } else if (plot.type === "heat") {
    const coverage = plot.chart_id === "coverage";
    const cols = unique(points.map(p => coverage ? p.group : p.label));
    const rows = unique(points.map(p => coverage ? p.label : p.group));
    const indexed = new Map(points.map(p => [JSON.stringify(coverage ? [p.label, p.group] : [p.group, p.label]), p]));
    const cells = rows.map(row => cols.map(col => indexed.get(JSON.stringify([row, col]))));
    const coverageScale = [[0,"#f6dfab"], [.5999,"#b67516"], [.6,"#83b2d0"], [.8999,"#3274a1"], [.9,"#284766"], [1,"#173653"]];
    traces = [{type: "heatmap", x: cols.map(safe), y: rows.map(safe), z: cells.map(r => r.map(p => p?.value ?? null)),
      customdata: cells, xgap: 2, ygap: 2, colorscale: coverage ? coverageScale : [[0,"#edf6f6"],[.5,"#63a9b0"],[1,"#10566c"]],
      zmin: 0, ...(coverage ? {zmax: 100} : {}), colorbar: {thickness: 10},
      hovertext: cells.map(r => r.map(p => p ? hover(p).replace("<extra></extra>", "") : "")),
      hovertemplate: "%{hovertext}<extra></extra>", hoverongaps: false}];
    if (plot.chart_id === "joint") {
      // Heatmaps provide click targets. A transparent scatter layer adds
      // selectable cell centers for Plotly's rectangular brush.
      traces.push({type: "scatter", mode: "markers", x: points.map(p => safe(p.label)),
        y: points.map(p => safe(p.group)), customdata: points, hoverinfo: "skip",
        marker: {size: 12, opacity: .001}, selected: {marker: {opacity: .25, color: teal}}});
    }
    layout.yaxis.autorange = "reversed";
    if (plot.axes) {
      layout.xaxis.title = {text: plot.axes[0]};
      layout.yaxis.title = {text: plot.axes[1]};
    }
    layout.height = Math.max(270, Math.min(720, 75 + rows.length * 18));
  } else if (plot.type.startsWith("lab_")) {
    const facetGroups = ["A", "B", "C"];
    layout.height = narrow ? 495 : 315;
    layout.grid = {rows: narrow ? 3 : 1, columns: narrow ? 1 : 3, pattern: "independent", ygap: .22, xgap: .17};
    const visits = unique(points.map(p => p.visit)).sort((a, b) => a - b);
    const levels = unique(points.map(p => p.label));
    const numeric = plot.type === "lab_numeric";
    if (!numeric) {
      layout.showlegend = true;
      layout.barmode = "stack";
      layout.legend = {orientation: "h", y: -.25, font: {size: 11}};
      layout.margin.b = 78;
    }
    const rangeValues = numeric ? points.flatMap(p => [p.value, p.low, p.high]).filter(Number.isFinite) : [];
    const maxCount = numeric ? null : Math.max(1, ...facetGroups.flatMap(group => visits.map(visit =>
      points.filter(p => p.group === group && p.visit === visit).reduce((sum, p) => sum + p.value, 0))));
    const span = rangeValues.length ? (Math.max(...rangeValues) - Math.min(...rangeValues) || 1) * .08 : 0;
    const range = numeric && rangeValues.length ? [Math.min(...rangeValues) - span, Math.max(...rangeValues) + span] :
      !numeric ? [0, maxCount * 1.1] : undefined;
    facetGroups.forEach((group, index) => {
      const suffix = index ? String(index + 1) : "";
      const matching = points.filter(p => p.group === group);
      const axes = {xaxis: "x" + suffix, yaxis: "y" + suffix};
      const ticks = {tickmode: "linear", dtick: 1, range: [visits[0] - .5, visits.at(-1) + .5]};
      layout["xaxis" + suffix] = axis({...ticks, title: {text: `History ${group}`, font: {color: history[group], size: 12}}});
      layout["yaxis" + suffix] = axis(range ? {range} : {});
      if (numeric) {
        const cells = Array.from({length: Math.min(visits.at(-1) - visits[0] + 1, 300)}, (_, i) => i + visits[0])
          .map(visit => matching.find(p => p.visit === visit) || {visit, value: null});
        traces.push(series(cells, {...axes, type: "scatter", mode: "lines+markers", connectgaps: false,
          x: cells.map(p => p.visit), y: cells.map(p => p.value),
          marker: {color: history[group], symbol: index}, line: {color: history[group]},
          error_y: {type: "data", symmetric: false, array: cells.map(p => p.high == null ? null : p.high - p.value),
            arrayminus: cells.map(p => p.low == null ? null : p.value - p.low)}}));
      } else {
        levels.forEach((level, j) => {
          const cells = matching.filter(p => p.label === level);
          traces.push(series(cells, {...axes, type: "bar", name: safe(level), legendgroup: String(j),
            showlegend: index === 0, x: cells.map(p => p.visit), y: cells.map(p => p.value),
            marker: {color: palette[j % palette.length], pattern: {shape: ["", "/", "x", "."][j % 4]}}}));
        });
      }
    });
  }
  node.style.height = layout.height + "px";
  await Plotly.react(node, traces, layout, {responsive: true, displaylogo: false, displayModeBar: false});
  if (!current()) return;
  node.removeAllListeners?.("plotly_click");
  node.removeAllListeners?.("plotly_selected");
  node.removeAllListeners?.("plotly_deselect");
  node.on("plotly_click", event => {
    const point = event.points?.[0]?.customdata;
    if (current() && point?.label) onMark(point);
  });
  node.on("plotly_selected", event => {
    const items = (event?.points || []).map(point => point.customdata).filter(point => point?.filter);
    if (current() && items.length) onBrush(items);
  });
  node.on("plotly_deselect", () => { if (current()) onBrush([]); });
  node.dataset.renderedRevision = plot.interactionRevision;
}
