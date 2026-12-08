"""Private, offline, ordered audit of the active Effective publication.

The report compares Step 10 and the final Effective, not intermediate states.
Rule grouping is reconstructed and must not be interpreted as inference logs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path

import pyarrow as pa

from .application import HISTORY_COLUMNS
from .effective_values import REDUNDANT_LAB_TEXT, choose_effective
from .inventory import LAB, route
from .note_recovery import is_reference
from .derived_recovery_report import DERIVED, TRANSITIONS, temporal_scope

# Ordered according to update_effective / choose_effective(compact=True) /
# recalculate_serology, not an assertion that eight independent passes ran.
STAGES = (
    ("redundant", "Redundant laboratory text", "#176b87",
     "Parallel laboratory text columns can duplicate a structured representation.",
     "Remove only the explicitly enumerated REDUNDANT_LAB_TEXT columns. No numerical reconstruction is implied."),
    ("literal", "Literal results and empty inputs", "#4263a4",
     "Censored results and missing or whitespace-only inputs must not be confused with clinical findings.",
     "Preserve standalone limits and nulls; normalize whitespace-only text to the empty string."),
    ("nonresult", "Administrative and specimen non-results", "#a45d18",
     "Cancelled tests, pending results and specimen problems are not clinical observations.",
     "Recognize complete non-result tokens and return an empty string, not a negative test."),
    ("hla", "HLA nomenclature", "#7653a6",
     "Allele nomenclature may vary in punctuation or formatting.",
     "Apply the HLA formatter when it can represent the result; unresolved text follows the extraction path."),
    ("narrative", "Complex clinical narratives", "#a53e68",
     "Reports may mix clinical findings with method, reference, historical or administrative text.",
     "Route complex text to local extraction and format the result. Original assay context and execution trace are needed to establish actual model attribution."),
    ("concise", "Concise and urinary results", "#148078",
     "Short laboratory responses can contain inconsistent spelling or grading.",
     "Preserve concise text when no rule applies; use the configured urinary formatter where applicable."),
    ("history", "Episode-level serology and HLA history", "#526b37",
     "Previously derived history may no longer match the harmonized source evidence.",
     "Recompute existing Step 01 cumulative positivity, as-of HLA and consensus fields from eligible BTRIS observations when inputs are available."),
    ("baseline", "Baseline serology", "#91563e",
     "Baseline covariates may depend on source observations whose representation changed.",
     "Recompute the seven existing baseline fields with Step 20b when required sources are available; otherwise retain existing values."),
    ("control", "Other fields and reconciliation", "#596776",
     "Fields outside the active rules, or differences not attributable from the endpoint snapshots, need separate review.",
     "Inventory the remaining eligible fields without claiming a cleaning mechanism; review unexpected changes or removals."),
)
BASELINE = frozenset("sero__baseline_" + n for n in (
    "anti_ro_ssa", "anti_la_ssb", "ana", "rf", "cryoglobulinemia", "low_c4", "leukopenia"))
HISTORY = frozenset("sero__" + n for n in HISTORY_COLUMNS)
OUTCOMES = ("unchanged", "changed", "new_value", "new_empty", "new_null", "removed")
OUTCOME_COLORS = ("#aabac8", "#177f75", "#2874bd", "#d28a32", "#ad5371", "#7664a0")
STAGE_LABELS = {s[0]: s[1] for s in STAGES}


def classify(row, cfg):
    """Assign each before/after pair once using rule-compatible source patterns.

    Actual assay comments may change routing; this is deliberately not a
    replay, not a validated decision log and not evidence of GPT-OSS use.
    """
    if row["effective_origin"] == "manual_correction":
        return "control"
    variable = row["variable"]
    raw = json.loads(row["raw_json"])
    if variable in REDUNDANT_LAB_TEXT:
        return "redundant"
    if variable in HISTORY:
        return "history"
    if variable in BASELINE:
        return "baseline"
    match = LAB.fullmatch(variable)
    if not match or match[2] != "text" or (raw is not None and not isinstance(raw, str)):
        return "control"
    concept, family = route(variable, cfg)
    decision = choose_effective(pa.scalar(raw, type=pa.string()), pa.string(),
                                dict(variable=variable, concept=concept, family=family, context_json="{}"),
                                (), (), {}, cfg["normalization"], compact=True)
    return {
        "source null": "literal", "literal result": "literal", "empty result": "literal",
        "non-result": "nonresult", "HLA nomenclature": "hla",
        "requires clinical extraction": "narrative", "concise result": "concise",
    }.get(decision.reason, "control")


def outcome(row):
    if row["effective_origin"] == "dropped_column":
        return "removed"
    raw, final = row["raw_json"], row["effective_json"]
    if raw == final:
        return "unchanged"
    if final == "null":
        return "new_null"
    if final == '""':
        return "new_empty"
    if raw in ("null", '""'):
        return "new_value"
    return "changed"


def change_class(row):
    raw, final = row["raw_json"], row["effective_json"]
    result = outcome(row)
    if result == "removed":
        return "column_removed"
    if result == "unchanged":
        return "missingness_preserved" if raw in ("null", '""') else "value_preserved"
    if row["variable"] in DERIVED:
        if result == "new_value":
            return "derived_value_recovery"
        if result in ("new_null", "new_empty") and raw not in ("null", '""'):
            return "derived_value_invalidation"
        if raw in ("null", '""') and final in ("null", '""'):
            return "missing_state_changed"
        return "derived_value_changed"
    a, b = json.loads(raw), json.loads(final)
    if isinstance(a, str) and isinstance(b, str) and a.lower() == b.lower():
        return "lexical_case_normalization"
    if is_reference(a):
        return "reference_without_result" if b in (None, "") else "reference_to_result_candidate"
    if result == "new_value":
        return "nonderived_value_added_review"
    if result in ("new_null", "new_empty"):
        return "missing_state_changed" if raw in ("null", '""') else "result_removed_review"
    return "other_observed_change"


def build_stage_tables(audit, cfg):
    """Build a mutually exclusive weighted cell inventory and variable summary."""
    annotated = []
    counts = defaultdict(Counter)
    before, after = defaultdict(set), defaultdict(set)
    for row in audit.to_pylist():
        stage, result = classify(row, cfg), outcome(row)
        key = stage, row["variable"], row["family"]
        n = row["occurrences"]
        counts[key][result] += n
        if row["raw_json"] not in ("null", '""'):
            before[key].add(row["raw_json"])
            counts[key]["source_nonempty"] += n
        if row["effective_json"] not in (None, "null", '""'):
            after[key].add(row["effective_json"])
            counts[key]["final_nonempty"] += n
        annotated.append(dict(row, stage=stage, outcome=result, change_class=change_class(row)))
    audit_schema = pa.schema([*audit.schema, ("stage", pa.string()), ("outcome", pa.string()), ("change_class", pa.string())])
    fields = (*OUTCOMES, "source_nonempty", "final_nonempty", "distinct_before", "distinct_after")
    summary_schema = pa.schema([("stage", pa.string()), ("variable", pa.string()), ("family", pa.string()),
                                *[(name, pa.int64()) for name in fields]])
    summaries = [
        dict(stage=stage, variable=variable, family=family,
             **{name: counter[name] for name in (*OUTCOMES, "source_nonempty", "final_nonempty")},
             distinct_before=len(before[key]), distinct_after=len(after[key]))
        for key, counter in sorted(counts.items())
        for stage, variable, family in [key]
    ]
    assert sum(row["occurrences"] for row in annotated) == sum(
        sum(row[k] for k in OUTCOMES) for row in summaries)
    return {
        "effective_stage_value_audit": pa.Table.from_pylist(annotated, schema=audit_schema),
        "effective_stage_variable_summary": pa.Table.from_pylist(summaries, schema=summary_schema),
    }


def esc(value):
    return escape("—" if value is None else str(value), quote=True)


def sort_value(column, value):
    """Use typed values for sorting, preserving the displayed JSON literals."""
    if column in {"raw_json", "effective_json"} and value is not None:
        return json.loads(value)
    return value


def sort_header(column, label=None):
    return (f"<th scope='col' aria-sort='none'><button type='button' class='sort-button'>"
            f"{esc(label or column.replace('_', ' '))}<span aria-hidden='true' class='sort-mark'>↕</span></button></th>")


def table(rows, columns, *, kind="summary"):
    head = "".join(sort_header(c) for c in columns)
    body = []
    for row in rows:
        attrs = f" data-variable='{esc(row['variable'])}'" if "variable" in row else ""
        if "outcome" in row:
            attrs += f" data-outcome='{esc(row['outcome'])}'"
        if "transition" in row:
            attrs += f" data-transition='{esc(row['transition'])}'"
        cells = []
        for c in columns:
            v = row.get(c)
            encoded = esc(json.dumps(sort_value(c, v), ensure_ascii=False))
            display = esc(v)
            if c == "variable" and kind == "recovery-summary":
                display = f"<button type='button' class='variable-link' data-recovery-variable='{esc(v)}'>{display}</button>"
            if c == "variable" and kind == "stage-summary":
                display = f"<button type='button' class='variable-link' data-pick-variable='{esc(v)}'>{display}</button>"
            cells.append(f"<td data-sort='{encoded}'>{display}</td>")
        body.append(f"<tr{attrs}>" + "".join(cells) + "</tr>")
    return (f"<div class='table-wrap'><p class='table-count' role='status'>{len(rows):,} rows</p>"
            f"<div class='scroll'><table data-kind='{kind}'><thead><tr>{head}</tr></thead>"
            "<tbody>" + "".join(body) + "</tbody></table></div></div>")


def changed(row):
    return sum(row[k] for k in OUTCOMES[1:])


def dot_plot(rows):
    """Paired dot plot: exact distinct nonempty values, per variable and stage."""
    ranked = sorted(rows, key=lambda r: (-changed(r), -r["source_nonempty"], r["variable"]))[:12]
    if not ranked:
        return "<p>No eligible variables in this section.</p>"
    maximum = max(1, *(max(r["distinct_before"], r["distinct_after"]) for r in ranked))
    h = 58 + len(ranked) * 35
    parts = [f"<svg viewBox='0 0 900 {h}' role='group' aria-label='Paired distinct value counts before and after' class='plot'>"]
    for i in range(5):
        x = 390 + i * 110
        parts.append(f"<line x1='{x}' x2='{x}' y1='25' y2='{h-25}' stroke='#e2e8ef'/><text x='{x}' y='16' text-anchor='middle'>{maximum*i/4:.1f}</text>")
    for i, row in enumerate(ranked):
        y = 43 + i * 35
        a = 390 + 440 * row["distinct_before"] / maximum
        b = 390 + 440 * row["distinct_after"] / maximum
        name = row["variable"]
        label = name if len(name) <= 52 else name[:49] + "…"
        parts.append(f"<g class='plot-choice' role='button' tabindex='0' aria-pressed='false' "
                     f"data-pick-variable='{esc(name)}' aria-label='Inspect {esc(name)}'>"
                     f"<title>{esc(name)}: {row['distinct_before']} → {row['distinct_after']}</title>"
                     f"<rect class='plot-hit' x='0' y='{y-16}' width='900' height='32' rx='5'/>"
                     f"<text x='5' y='{y+4}'>{esc(label)}</text>"
                     f"<line x1='{a}' x2='{b}' y1='{y-3}' y2='{y+3}' stroke='#9baab8' stroke-width='2'/>"
                     f"<circle cx='{a}' cy='{y-3}' r='5' fill='#fff' stroke='#4263a4' stroke-width='2'/>"
                     f"<circle cx='{b}' cy='{y+3}' r='5' fill='#148078'/>"
                     f"<text x='890' y='{y+4}' text-anchor='end'>{row['distinct_before']} → {row['distinct_after']}</text></g>")
    return "".join(parts) + "</svg>"


def heatmap(rows):
    """Outcome matrix: exact weighted cell counts; color scales within each row."""
    if not rows:
        return "<p>No eligible variables in this section.</p>"
    ranked = sorted(rows, key=lambda r: (-changed(r), r["variable"]))[:12]
    head = "".join(sort_header(k) for k in OUTCOMES)
    body = []
    for row in ranked:
        maximum = max(1, *(row[k] for k in OUTCOMES))
        name = esc(row["variable"])
        cells = "".join(
            f"<td data-sort='{row[k]}' style='background:rgba(20,128,120,{0.04+0.36*row[k]/maximum:.3f})'>"
            f"<button type='button' class='heat-choice' data-pick-variable='{name}' "
            f"aria-pressed='false' aria-label='Inspect {name}, {k}: {row[k]:,}'>{row[k]:,}</button></td>"
            for k in OUTCOMES)
        body.append(f"<tr data-variable='{name}'><th scope='row' data-sort='{esc(json.dumps(row['variable']))}'>"
                    f"<button type='button' class='variable-link' data-pick-variable='{name}' aria-pressed='false'>{name}</button></th>"
                    + cells + "</tr>")
    return ("<div class='table-wrap'><p class='table-count' role='status'>"
            f"{len(ranked):,} rows</p><div class='scroll'><table class='heat' data-kind='heat'>"
            "<thead><tr>" + sort_header("variable", "Variable") + head + "</tr></thead><tbody>"
            + "".join(body) + "</tbody></table></div></div>")


def flow(totals):
    """Weighted ribbons from reconstructed rule groups to observed end states."""
    # Exclude no eligible groups from width calculations but keep their map cards.
    total = sum(sum(totals[s[0]][k] for k in OUTCOMES) for s in STAGES)
    if not total:
        return "<p>No audited clinical cells.</p>"
    height, gap = 300, 14
    scale = height / total
    left, right = {}, {}
    y = 34
    for key, *_ in STAGES:
        left[key] = y
        y += scale * sum(totals[key][k] for k in OUTCOMES) + gap
    y = 34
    for k in OUTCOMES:
        right[k] = y
        y += scale * sum(totals[s[0]][k] for s in STAGES) + gap
    starts, ends = left.copy(), right.copy()
    parts = ["<svg viewBox='0 0 960 490' role='group' aria-label='Cell-count flow from rule groups to final states' class='plot'>"]
    for stage, label, color, *_ in STAGES:
        nstage = sum(totals[stage][k] for k in OUTCOMES)
        for k, dest_color in zip(OUTCOMES, OUTCOME_COLORS):
            n = totals[stage][k]
            if not n:
                continue
            a, b, width = starts[stage], ends[k], n * scale
            parts.append(f"<path class='flow-choice' role='button' tabindex='0' aria-label='Inspect {esc(label)}, {esc(k)}' data-flow-stage='{stage}' data-flow-outcome='{k}' d='M300 {a} C440 {a}, 520 {b}, 660 {b} L660 {b+width} C520 {b+width},440 {a+width},300 {a+width} Z' fill='{dest_color}' fill-opacity='.44'><title>{esc(label)} → {esc(k)}: {n:,} cells</title></path>")
            starts[stage] += width
            ends[k] += width
        parts.append(f"<rect x='289' y='{left[stage]}' width='11' height='{max(1,nstage*scale)}' fill='{color}'/>"
                     f"<text x='280' y='{left[stage]+max(5,nstage*scale/2)+4}' text-anchor='end'>{esc(label)} · {nstage:,}</text>")
    for k, color in zip(OUTCOMES, OUTCOME_COLORS):
        n = sum(totals[s[0]][k] for s in STAGES)
        parts.append(f"<rect x='660' y='{right[k]}' width='11' height='{max(1,n*scale)}' fill='{color}'/>"
                     f"<text x='680' y='{right[k]+max(5,n*scale/2)+4}'>{esc(k.replace('_',' '))} · {n:,}</text>")
    return "".join(parts) + "</svg>"


CSS = """
:root{color-scheme:light;--ink:#233443;--muted:#586b7d;--line:#dce5ec}
*{box-sizing:border-box}body{margin:0;background:#f3f6f9;color:var(--ink);font:14px/1.55 system-ui,sans-serif}
main{max-width:1520px;margin:auto;padding:28px}header,section{background:#fff;border:1px solid var(--line);border-radius:14px;margin-bottom:24px;padding:24px}
header{background:linear-gradient(115deg,#142d46,#1b5263);color:#fff;padding:32px}
header p{color:#e3eef2;max-width:1000px}h1{font-size:clamp(26px,4vw,40px);margin:0}h2{font-size:23px;margin:0 0 12px}h3{font-size:16px;margin:12px 0 6px}p{margin:6px 0 12px;color:var(--muted)}
.kicker{font-size:11px;letter-spacing:.13em;text-transform:uppercase;font-weight:700}
.notice{border-left:4px solid #bf842d;padding:10px 14px;background:#fffaef;color:#664817}
.cards,.map,.story,.figures{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(185px,1fr))}
.cards div{border:1px solid var(--line);border-radius:9px;padding:14px;background:#f8fafc}
.cards strong{display:block;font-size:25px;font-variant-numeric:tabular-nums}
.map a{display:block;color:var(--ink);text-decoration:none;border:1px solid var(--line);border-top:5px solid var(--accent);border-radius:9px;padding:13px;background:#fff}
.map a:hover,.map a:focus{outline:2px solid var(--accent)}.map b{display:block;color:var(--accent)}
.stage{border-top:7px solid var(--accent);scroll-margin-top:86px}.stage .kicker{color:var(--accent)}
.story>div{border-left:3px solid var(--accent);padding:0 12px;background:#f8fafc;border-radius:4px}
.figures{grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));margin:18px 0}
figure{margin:0;padding:12px;border:1px solid var(--line);border-radius:10px;min-width:0}
figcaption{font-size:12px;color:var(--muted);margin:8px 0}.plot{width:100%;height:auto;min-height:100px}
svg text{font-family:system-ui,sans-serif;font-size:10px;fill:#233443}
.scroll{overflow:auto;max-height:490px;border:1px solid var(--line);border-radius:7px}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top;white-space:pre-wrap;overflow-wrap:anywhere;min-width:84px}
thead th{position:sticky;top:0;background:#eaf0f5;z-index:1}td:first-child{min-width:160px}
tbody tr:nth-child(even){background:#f8fafc}.heat td{text-align:right;font-variant-numeric:tabular-nums}
details{margin:14px 0}summary{cursor:pointer;font-weight:650;color:var(--accent,#176b87);padding:8px 0}
.toolbar{position:sticky;top:0;z-index:5;background:#f3f6f9f5;padding:10px 0;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
input[type=search]{width:min(100%,500px);padding:10px;border:1px solid #a8b8c5;border-radius:7px;font:inherit}
a{color:#176b87}small{color:var(--muted)}[hidden]{display:none!important}
@media(max-width:650px){main{padding:12px}header,section{padding:16px}.figures{display:block}figure{margin:12px 0}}
.sort-button{display:flex;align-items:center;justify-content:space-between;gap:8px;width:100%;border:0;background:transparent;color:inherit;font:inherit;font-weight:650;text-align:left;cursor:pointer;padding:0}
.sort-mark{color:#657687;font-size:12px}.sort-button:hover,.variable-link:hover{text-decoration:underline}
button:focus-visible,select:focus-visible,.plot-choice:focus-visible,.flow-choice:focus-visible{outline:2px solid #176b87;outline-offset:2px}
.table-count{font-size:12px;margin:6px 0;color:var(--muted);font-variant-numeric:tabular-nums}
.plot-choice,.flow-choice{cursor:pointer;outline:none}.plot-hit{fill:transparent;stroke:transparent}
.plot-choice:hover .plot-hit,.plot-choice:focus-visible .plot-hit{fill:#e7f1f4;stroke:#a3c5cf}
.plot-choice[aria-pressed=true] .plot-hit{fill:#d6ebef;stroke:#176b87}
.flow-choice:hover,.flow-choice:focus-visible{fill-opacity:.85;stroke:#233443;stroke-width:.6}
.variable-link,.heat-choice{border:0;background:transparent;font:inherit;color:inherit;cursor:pointer;text-align:left;padding:0}
.variable-link{color:#176b87;text-decoration:underline;text-underline-offset:2px;overflow-wrap:anywhere}
.heat-choice{width:100%;text-align:right}.heat tr.is-selected{outline:2px solid var(--accent);outline-offset:-2px}
.stage-tools{display:flex;gap:12px;align-items:center;flex-wrap:wrap;border:1px solid var(--line);background:#f8fafc;border-radius:9px;padding:12px;margin:14px 0}
.stage-tools select{max-width:100%;min-width:0;font:inherit;padding:7px;border:1px solid #a8b8c5;border-radius:5px;background:white}
.stage-tools button{font:inherit;padding:7px 10px;background:white;border:1px solid #a8b8c5;border-radius:5px;cursor:pointer}
.stage-tools button:disabled{opacity:.45;cursor:default}.stage-tools .selection-status{flex-basis:100%;margin:0;color:var(--accent);font-weight:600}
@media print{.toolbar,.stage-tools{display:none}.scroll{max-height:none;overflow:visible}section{break-inside:avoid-page}body{background:white}}
"""


def render_recovery(tables):
    """A separate drill-down; never added to the disjoint stage totals."""
    rows = tables["effective_derived_recovery_summary"].to_pylist()
    pairs = tables["effective_derived_recovery_pairs"].to_pylist()
    evidence = tables["effective_hla_recovery_evidence"].to_pylist()
    overview = tables["effective_derived_recovery_overview"].to_pylist()[0]
    recovered = sum(r["recovered_from_null"] + r["recovered_from_empty"] for r in rows)
    invalidated = sum(r["invalidated_to_null"] + r["invalidated_to_empty"] for r in rows)
    affected = sum(r["recovered_from_null"] + r["recovered_from_empty"] > 0 for r in rows)
    options = "".join(f"<option value='{esc(r['variable'])}'>{esc(r['variable'])}</option>" for r in rows)
    cards = "".join(f"<div>{esc(label)}<strong>{n:,}</strong></div>" for label,n in (
        ("Recovered episode cells", recovered), ("Unique patients with any recovery", overview["recovered_patients_any_derived"]),
        ("Variables with recovery", affected), ("Invalidated episode cells", invalidated)))
    graph = ["<svg viewBox='0 0 900 120' role='group' aria-label='Derived missingness transitions' class='plot'>"]
    for i,(label,n,k,color) in enumerate((
        ("null → value",sum(r["recovered_from_null"] for r in rows),"recovered_from_null","#2874bd"),
        ("empty → value",sum(r["recovered_from_empty"] for r in rows),"recovered_from_empty","#148078"),
        ("value → null",sum(r["invalidated_to_null"] for r in rows),"invalidated_to_null","#ad5371"),
        ("value → empty",sum(r["invalidated_to_empty"] for r in rows),"invalidated_to_empty","#a45d18"))):
        x = 10+i*222
        graph.append(f"<g role='button' tabindex='0' class='plot-choice' data-recovery-transition='{k}' aria-pressed='false' aria-label='{esc(label)}: {n}'>"
                     f"<rect x='{x}' y='8' width='210' height='98' rx='8' fill='{color}' fill-opacity='.10' stroke='{color}'/>"
                     f"<rect class='plot-hit' x='{x}' y='8' width='210' height='98' rx='8'/>"
                     f"<text x='{x+105}' y='40' text-anchor='middle' style='font-size:14px'>{esc(label)}</text>"
                     f"<text x='{x+105}' y='76' text-anchor='middle' style='font-size:26px;font-weight:700'>{n:,}</text></g>")
    graph.append("</svg>")
    ranked = sorted(rows, key=lambda r: (-(r["recovered_from_null"]+r["recovered_from_empty"]+r["invalidated_to_null"]+r["invalidated_to_empty"]),r["variable"]))[:12]
    points = ["<svg viewBox='0 0 900 "+str(50+35*len(ranked))+"' role='group' aria-label='Derived missingness paired dot plot' class='plot'>"]
    maximum = max([1]+[r["episodes"] for r in ranked])
    for i,r in enumerate(ranked):
        y = 30+35*i
        a = r["unchanged_missing"]+r["missing_state_changed"]+r["recovered_from_null"]+r["recovered_from_empty"]
        b = r["unchanged_missing"]+r["missing_state_changed"]+r["invalidated_to_null"]+r["invalidated_to_empty"]
        x1,x2 = 440+380*a/maximum,440+380*b/maximum
        name = r["variable"]
        points.append(f"<g role='button' tabindex='0' class='plot-choice' data-recovery-variable='{esc(name)}' aria-pressed='false' aria-label='Inspect {esc(name)}'>"
                      f"<title>{esc(name)}: {a} → {b} missing episode cells</title><rect class='plot-hit' x='0' y='{y-16}' width='900' height='32' rx='5'/>"
                      f"<text x='5' y='{y+4}'>{esc(name)}</text><line x1='{x1}' x2='{x2}' y1='{y-3}' y2='{y+3}' stroke='#9baab8' stroke-width='2'/>"
                      f"<circle cx='{x1}' cy='{y-3}' r='5' fill='white' stroke='#4263a4' stroke-width='2'/><circle cx='{x2}' cy='{y+3}' r='5' fill='#148078'/>"
                      f"<text x='895' y='{y+4}' text-anchor='end'>{a} → {b}</text></g>")
    points.append("</svg>")
    transition_options = "".join(f"<option value='{k}'>{esc(k.replace('_',' '))}</option>" for k in TRANSITIONS)
    return f"""<section id='derived-recovery' style='border-top:7px solid #2874bd;--accent:#2874bd'>
<div class='kicker'>Focused audit · Derived features</div><h2>Derived feature recovery and missingness</h2>
<p>Recomputed serology and HLA are not new measurements or statistical imputations. A newly populated cell is an observed endpoint transition, not proof of the mechanism. Counts are episode-variable cells, except explicitly labeled distinct patients. This drill-down overlaps stages 07–08 and must not be added to the overall totals.</p>
<div class='cards'>{cards}</div>
<div class='figures'><figure><h3>Missingness transitions</h3>{"".join(graph)}<figcaption>Select a transition to filter the detail tables.</figcaption></figure>
<figure><h3>Missing episode cells before → after</h3>{"".join(points)}<figcaption>Open dot = original; filled dot = Effective. Click a variable (top 12 by missingness changes).</figcaption></figure></div>
<p class='notice'><b>Temporal caution:</b> patient consensus uses all eligible history, potentially including later measurements. As-of and cumulative positivity use measurement dates through the episode; measurement date is not necessarily result availability date. Baseline has its own source selection policy.</p>
<div class='stage-tools'><label>Variable <select id='recovery-variable'><option value=''>All variables</option>{options}</select></label>
<label>Transition <select id='recovery-transition'><option value='all'>All transitions</option><option value='differences'>All differences</option>{transition_options}</select></label>
<button id='recovery-reset' type='button'>Reset recovery filters</button></div>
<h3>Variable-level recovery and invalidation</h3>{table(rows,("variable","temporal_scope","episodes",*TRANSITIONS,"recovered_patients","invalidated_patients"),kind="recovery-summary")}
<h3>Original → Effective pairs</h3>{table(pairs,("variable","temporal_scope","raw_json","effective_json","transition","occurrences","patients"),kind="recovery-pairs")}
<h3>HLA source evidence and conflict checks</h3>
<p>Source status: {esc(overview["source_status"])}. For HLA only, this is a deterministic reconstruction using currently accessible eligible BTRIS observations and the literal HLA formatter; it cannot prove that the historical refresh used this evidence or validate model-extracted narratives. Original source literals and formatted literals are sets of unique strings (case-folded for comparison). Observation counts are per patient and temporal scope, not additive across repeated episodes. Other serology and baseline variables have endpoint counts only.</p>
{table(evidence,("variable","temporal_scope","raw_json","effective_json","transition","evidence_status","source_literals","formatted_literals","source_observations_per_scope","occurrences","patients"),kind="recovery-evidence")}
<p><a href='effective_derived_recovery_summary.csv'>Recovery summary CSV</a> · <a href='effective_derived_recovery_pairs.csv'>Recovery pairs CSV</a> · <a href='effective_hla_recovery_evidence.csv'>HLA evidence CSV</a> · <a href='#top'>Back to report map</a></p></section>"""


def render(path, original, wide, tables):
    audit = tables["effective_stage_value_audit"].to_pylist()
    variables = tables["effective_stage_variable_summary"].to_pylist()
    grouped, pairs = defaultdict(list), defaultdict(list)
    totals = defaultdict(Counter)
    for row in variables:
        grouped[row["stage"]].append(row)
        totals[row["stage"]].update({k: row[k] for k in OUTCOMES})
    for row in audit:
        pairs[row["stage"]].append(row)
    overview = [
        ("Episodes", wide.num_rows), ("Columns before", original.num_columns),
        ("Columns after", wide.num_columns),
        ("Audited changed retained cells", sum(totals[s[0]][k] for s in STAGES for k in ("changed","new_value","new_empty","new_null"))),
        ("Removed columns", len(set(original.column_names) - set(wide.column_names))),
    ]
    cards = "<div class='cards'>" + "".join(f"<div>{esc(label)}<strong>{n:,}</strong></div>" for label,n in overview) + "</div>"
    nav = "<nav class='map' aria-label='Report map'>" + "".join(
        f"<a href='#{key}' style='--accent:{color}'><b>{i:02d} · {esc(label)}</b>{len(grouped[key]):,} eligible variables</a>"
        for i,(key,label,color,*_) in enumerate(STAGES,1)) + "<a href='#derived-recovery' style='--accent:#2874bd'><b>Deep dive · Derived feature recovery</b>Missingness and source evidence</a></nav>"
    sections = []
    columns = ("variable","family","source_nonempty","final_nonempty","distinct_before","distinct_after",*OUTCOMES)
    for i,(key,label,color,problem,action) in enumerate(STAGES,1):
        rows = sorted(grouped[key], key=lambda r: (-changed(r),r["variable"]))
        values = sorted(pairs[key], key=lambda r: (r["outcome"]=="unchanged",-r["occurrences"],r["variable"],r["raw_json"]))
        impact = sum(changed(r) > 0 for r in rows)
        n = sum(totals[key][k] for k in OUTCOMES)
        delta = sum(totals[key][k] for k in OUTCOMES[1:])
        options = "".join(f"<option value='{esc(r['variable'])}'>{esc(r['variable'])}</option>"
                          for r in sorted(rows, key=lambda row: row["variable"]))
        outcome_options = "".join(f"<option value='{k}'>{esc(k.replace('_', ' '))}</option>" for k in OUTCOMES)
        sections.append(f"""<section class='stage' id='{key}' style='--accent:{color}'>
<div class='kicker'>Cleaning sequence · {i:02d}</div><h2>{esc(label)}</h2>
<div class='story'><div><h3>Problem</h3><p>{esc(problem)}</p></div>
<div><h3>What the code does</h3><p>{esc(action)}</p></div>
<div><h3>Observed result</h3><p>{len(rows):,} eligible variables; {impact:,} with an observed difference. {delta:,} changed or removed cells out of {n:,} assigned cells.</p></div></div>
<div class='figures'><figure><h3>Representation before and after</h3>{dot_plot(rows)}
<figcaption>Open blue dot = original; filled teal dot = Effective. Distinct nonempty values among cells assigned to this rule group, not the full column. Click a variable to inspect its changed values below. Up to 12 variables ranked by changed/removed cells.</figcaption></figure>
<figure><h3>Outcome matrix</h3>{heatmap(rows)}<figcaption>Exact cell counts; shading is relative within each variable row. Click any cell or variable name to inspect the variable. Up to 12 variables.</figcaption></figure></div>
<div class='stage-tools'>
<label>Variable <select class='variable-select' aria-label='Variable in {esc(label)}'><option value=''>All variables</option>{options}</select></label>
<label>Result <select class='outcome-select' aria-label='Result in {esc(label)}'><option value='all'>All results</option><option value='differences'>Changed or removed</option>{outcome_options}</select></label>
<button type='button' class='clear-selection'>Reset section filters</button>
<p class='selection-status' role='status' aria-live='polite'>All variables · all results</p></div>
<details open><summary>Variables and observed results ({len(rows):,})</summary>{table(rows,columns,kind="stage-summary")}</details>
<details class='value-details'><summary>Original → Effective values ({len(values):,} unique pairs)</summary>
{table(values,("variable","raw_json","effective_json","outcome","occurrences","change_class"),kind="pairs")}</details>
<p><a href='#top'>Back to report map</a></p></section>""")
    recovery = render_recovery(tables)
    source_rows = tables["effective_variable_summary"].to_pylist()
    family_rows = tables["effective_family_summary"].to_pylist()
    reconciliation = table(family_rows, ("family","variables","retained_variables","cells","changed_cells","removed_cells","new_nulls","newly_empty_cells"))
    doc = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<meta http-equiv='Content-Security-Policy' content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>SjD | Semantic harmonization audit</title><style>{CSS}</style></head><body><main id='top'>
<header><div class='kicker'>SjD · Effective clinical dataset · Internal restricted</div>
<h1>From source data to harmonized clinical evidence</h1><p>Step 10 original → ordered cleaning rules → final Effective. A problem-oriented audit of the published dataset.</p></header>
<section><h2>Report map</h2><p>Follow the order of the operational cleaning code. The last section reconciles other fields.</p>{nav}
<p class='notice'><b>Interpretation:</b> these are endpoint comparisons, not intermediate snapshots or a historical execution log. Rule groups are reconstructed using the original cell text without assay context; actual extraction, recalc execution and clinical correctness cannot be inferred from a difference. Protected and identifier columns are excluded from cell audits. This report contains clinical text and is not the share CSV.</p></section>
<section><h2>Dataset overview</h2>{cards}<h3>How the audited cells ended up</h3>{flow(totals)}
<p>Ribbon width is proportional to the number of original episode-variable cells, including nulls. Removed means a dropped column, not a new null. New empty means an empty string; it is not a negative result. Each cell is assigned to exactly one rule group and outcome. A variable may appear in multiple sections. Select a ribbon to inspect that group and outcome.</p></section>
<div class='toolbar'><label for='search'><b>Search all tables</b></label><input id='search' type='search' placeholder='Variable, original value, effective result…' autocomplete='off'>
<label><input id='changes' type='checkbox'> Hide unchanged value pairs globally</label><button type='button' id='reset-all'>Reset all filters</button></div>
{"".join(sections)}
{recovery}
<section><h2>Cross-section reconciliation and exports</h2>{reconciliation}
<details><summary>Complete variable summary ({len(source_rows):,})</summary>{table(source_rows,("variable","family","cells","source_nonnull","effective_nonnull","changed_cells","removed_cells","new_nulls","newly_empty_cells"))}</details>
<p><a href='effective_stage_variable_summary.csv'>Stage variable CSV</a> · <a href='effective_stage_value_audit.csv'>Stage value-pair CSV</a> · <a href='effective_variable_summary.csv'>Global variable CSV</a> · <a href='effective_family_summary.csv'>Family CSV</a> · <a href='effective_value_audit.csv'>Global value-pair CSV</a></p></section>
<script>{Path(__file__).with_name("active_report.js").read_text(encoding="utf-8")}</script></main></body></html>"""
    path.write_text(doc, encoding="utf-8")
