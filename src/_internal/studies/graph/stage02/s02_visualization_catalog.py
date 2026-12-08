"""Restricted, local output handling and a dependency-free figure catalog."""

from contextlib import ExitStack, contextmanager
import html
import json
from pathlib import Path
import tempfile

import matplotlib as mpl
from matplotlib import pyplot as plt
import pandas as pd

from src.studies.graph._pipeline import digest, git_commit, stage_destinations
from .s02_visualization_data import AUDIT_COMMIT, ERRORS, audit, safe_reason
from .s02_visualization_plots import document, graph_positions, node_color, NODE_AREA, EDGE_WIDTH

MANIFEST_COLUMNS = ('figure_id', 'path', 'experiments', 'sources', 'filter', 'n',
                    'status', 'reason', 'patient_level', 'restricted', 'caption')
SUMMARY = '02_visualization_summary.md'
INTERPRETATION = ('C0 showed greater cell-level incompleteness and similar representation-weighted support. '
                  'Artificial masking generally shifted the evaluated representations toward the center, with a small '
                  'magnitude relative to the observed centrality difference. C0 was recovered after independently '
                  'refitting both high-support subsets. The evidence supports a reproducible central region influenced '
                  'by missing-data reconstruction. Clinical subtype status remains unvalidated.')


def protected_output(output, sources):
    output = output.resolve()
    audit.require(all(not output.is_relative_to(path) and not path.is_relative_to(output) for path in sources),
                  'VISUALIZATION_OUTPUT_OVERLAPS_FROZEN_INPUT')
    return output


@contextmanager
def temporary_file(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.writing-', suffix=path.suffix,
                                     delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Catalog:
    def __init__(self, output):
        self.output = output
        self.rows = []
        self.graphs = []
        self.notes = []
        self.originals = []
        self.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.output.chmod(0o700)

    def path(self, relative):
        relative = Path(relative)
        audit.require(not relative.is_absolute() and '..' not in relative.parts, 'INVALID_VISUALIZATION_OUTPUT_PATH')
        parent = self.output
        for piece in relative.parts[:-1]:
            parent = parent / piece
            audit.require(not parent.is_symlink(), 'SYMLINK_INSIDE_VISUALIZATION_OUTPUT')
            parent.mkdir(exist_ok=True, mode=0o700)
            parent.chmod(0o700)
        return self.output / relative

    def text(self, relative, content):
        with temporary_file(self.path(relative)) as path:
            path.write_text(content, encoding='utf-8')

    def table(self, relative, frame):
        with temporary_file(self.path(relative)) as path:
            frame.to_csv(path, index=False)

    def add(self, identifier, *, path='', status='PASS', reason='', experiments=(), sources=(),
            filters='', n=None, patient_level=False, caption=''):
        self.rows.append(dict(figure_id=identifier, path=path, experiments='|'.join(map(str, experiments)),
                              sources='|'.join(sources), filter=filters, n=n, status=status, reason=reason,
                              patient_level=patient_level, restricted=True, caption=caption))

    def figure(self, identifier, location, title, caption, build, *, partial='', **metadata):
        before = set(plt.get_fignums())
        try:
            fig = document(build(), title, caption)
            with ExitStack() as stack:
                for ext in ('png', 'pdf'):
                    path = stack.enter_context(temporary_file(self.path(f'{location}.{ext}')))
                    fig.savefig(path, dpi=300, facecolor='white', bbox_inches='tight',
                                metadata={'Title': title, 'Creator': 'Graph02 visualization'})
            for ext in ('png', 'pdf'):
                self.add(identifier, path=f'{location}.{ext}', caption=caption,
                         status='SKIPPED' if partial else 'PASS', reason=partial, **metadata)
        except ERRORS as exc:
            self.add(identifier, status='NOT_ESTIMABLE', reason=safe_reason(exc), caption=caption, **metadata)
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)

    def graph(self, graph, labels, matches, support, weighted):
        eid = graph.row.experiment_id
        nodes = sorted(graph.nodes)
        index = {node: i for i, node in enumerate(nodes)}
        layouts = {view: graph_positions(graph, view) for view in ('nerve', 'lens')}
        payload = dict(nodes=[], edges=[], markers=[])
        if support is not None:
            scores = {domain: support['support_nonstructural', domain]
                      for domain in sorted(audit.COVERAGE_DOMAINS)}
            scores['Clinical domains'] = support['balanced_support', 'CLINICAL']
            if weighted is not None and graph.row.representation == 'R0' and graph.row.method == 'I0' and graph.cohort == 'ALL' and graph.row.panel == 'NATIVE':
                scores['R0-weighted'] = weighted
        else:
            scores = {}
        for node in nodes:
            local, members = graph.nodes[node]
            sizes = {}
            for name, values in scores.items():
                value = values.reindex(sorted(members)).median()
                sizes[name] = float(value) if pd.notna(value) else None
            row = matches.loc[matches.candidate.eq(local) & matches.assigned] if matches is not None else None
            j = float(row.iloc[0].jaccard) if row is not None and len(row) else None
            payload['nodes'].append(dict(n=len(members), color=node_color(local, labels), local=f'c{local}',
                                         matched=f'C{labels[local]}' if local in labels else '', jaccard=j,
                                         support=sizes, **{view: [float(v) for v in loc[node]]
                                                           for view, loc in layouts.items()}))
        for a, b, data in graph.nerve.edges(data=True):
            payload['edges'].append([index[a], index[b], data['n_intersection']])
        # Coordinates are exported in local lens order with category colors, without patient identifiers.
        for patient, xy in graph.lens.iterrows():
            hard = graph.hard.get(patient)
            color = node_color(int(hard), labels) if hard is not None else '#A6ADB6'
            payload['markers'].append([float(xy.lens_1), float(xy.lens_2), color, patient not in graph.covered])
        relative = f'internal_data/{eid}.json'
        self.text(relative, json.dumps(payload, allow_nan=False, separators=(',', ':')))
        self.graphs.append(dict(id=eid, path=relative, representation=graph.row.representation, method=graph.row.method,
                                panel=graph.row.panel, draw=int(graph.row.draw), cohort=graph.cohort, title=graph.title,
                                colors=list(scores), n=len(graph.lens), covered=len(graph.covered),
                                hard=len(graph.hard), supported=graph.supported))

    def original_figures(self, release, audit_results):
        from urllib.parse import quote
        from os.path import relpath
        for name, expected in sorted(release.hashes.items()) if release is not None else []:
            relative = Path(name)
            if relative.suffix not in ('.png', '.pdf') or relative.is_absolute():
                continue
            path = (release.path / relative).resolve()
            locations = stage_destinations(release.path).values()
            if not any(path.is_relative_to(folder) for folder in locations) or not path.is_file():
                self.notes.append(f'Original Screen figure unavailable: {relative.name}.')
            elif digest(path) != expected:
                self.notes.append(f'Original Screen figure checksum mismatch: {relative.name}.')
            else:
                release.verified.add(name)
                self.originals.append((relative.name, quote(relpath(path, self.output))))
        if audit_results is not None:
            for name in audit.FIGURES:
                path = audit_results.folder / 'figures' / name
                if path.is_file() and path.resolve().is_relative_to(audit_results.folder):
                    self.originals.append((name, quote(relpath(path, self.output))))
                    self.notes.append(f'Original information-support figure lacks declared SHA-256: {name}.')

    def finish(self, release, results, label_mapping, diagnostics):
        manifest = pd.DataFrame(self.rows, columns=MANIFEST_COLUMNS)
        self.table('figure_manifest.csv', manifest)
        self.text('index.html', self.html())
        primary = {'Figure 1', 'Figure 2', 'Figure 3', 'Figure 4'}
        complete = primary <= set(manifest.loc[manifest.status.eq('PASS'), 'figure_id']) and bool(label_mapping)
        required = {f'A{i}' for i in range(1, 7)} | {f'B{i}' for i in range(1, 5)} | {f'C{i}' for i in range(1, 6)}
        complete &= required <= set(manifest.loc[manifest.status.eq('PASS'), 'figure_id'])
        expected_i5 = (manifest.figure_id.eq('R0/I5/NATIVE draw 0') & manifest.status.eq('NOT_ESTIMABLE') &
                       manifest.reason.str.startswith('NOT_ESTIMABLE ·'))
        complete &= not (manifest.status.ne('PASS') & ~expected_i5).any() and not diagnostics
        lines = ['# Graph02 visualization', '', f'Clinical delivery status: **{"COMPLETE" if complete else "PARTIAL / BLOCKED"}**.',
                 'All outputs are restricted and require disclosure review. The files are intended for local authorized use.',
                 f'Implementation commit: `{git_commit()}`. Frozen Screen generation commit: `{audit.SOURCE_COMMIT}`.',
                 f'Information-support execution commit: `{AUDIT_COMMIT}`.',
                 f'Execution dependencies: `{json.dumps(dict(audit.dependency_versions(), matplotlib=mpl.__version__), sort_keys=True)}`.',
                 '', '## Sources and integrity', '']
        if release:
            lines += [f'Reconstruction run identity: `{release.manifest["run_id"]}`.',
                      f'Frozen seed: `{release.manifest["seed"]}`.',
                      f'Reconstruction manifest observed SHA-256: `{digest(release.path / audit.MANIFEST)}`.',
                      'Verified SHA-256: ' + (', '.join(sorted(release.verified)) or 'none') + '.',
                      'Inputs without a declared SHA-256: ' + (', '.join(sorted(release.unhashed)) or 'none') + '.']
        if results is not None:
            lines += ['A/B/C has no checksum manifest. Observed SHA-256 for the original inputs:',
                      *[f'- `{name}` · `{value}`' for name, value in results.hashes.items()]]
        lines += ['', '## Graph03 label audit', '']
        if label_mapping:
            lines += ['| Screen | Graph03 | Exact union size |', '|---|---|---:|',
                      *[f'| C{x["screen_community"]} | C{x["graph03_community"]} | {x["n_patients"]} |' for x in label_mapping]]
        else:
            lines += ['Blocked. Exact one-to-one membership identity could not be verified.']
        counts = pd.DataFrame(self.graphs)
        lines += ['', '## Graph inventory', '']
        if len(counts):
            for (representation, method, panel, cohort), part in counts.groupby(['representation', 'method', 'panel', 'cohort']):
                lines.append(f'- {representation}/{method}/{panel} · {cohort}: {len(part)} graph(s), '
                             + ', '.join(f'draw {row.draw} {row.covered}/{row.n} covered' for row in part.itertuples()) + '.')
        else:
            lines += ['No graph was validated.']
        lines += ['', '## Diagnostics', '', *[f'- {note}' for note in [*diagnostics, *self.notes]]]
        for row in manifest.loc[manifest.status.ne('PASS')].drop_duplicates(['figure_id', 'reason']).itertuples():
            lines.append(f'- {row.figure_id} · {row.status} · {row.reason}')
        lines += ['', '## Figure catalog', '', '[Open the restricted catalog](index.html). Exact filters and sources are in `figure_manifest.csv`.',
                  'The network uses seeded topology layouts and lens panels retain the fitted coordinates. The interactive graph reads one derived JSON at a time over authorized local HTTP. The PNG/PDF catalog also works from a local file.',
                  '', '## Interpretation', '',
                  INTERPRETATION if complete else 'Interpret the available panels in conjunction with their individual provenance and limitations.']
        self.text(SUMMARY, '\n'.join(lines) + '\n')
        return complete

    def html(self):
        groups = {}
        for row in self.rows:
            if row['path'].endswith('.png'):
                groups.setdefault(row['path'].split('/')[0], []).append(row)
        sections = []
        for directory, rows in groups.items():
            figures = []
            for row in rows:
                title = html.escape(row['figure_id'])
                png = html.escape(row['path'], quote=True)
                pdf = png.removesuffix('.png') + '.pdf'
                figures.append(f'<article><h3>{title}</h3><a href="{pdf}">PDF</a>'
                               f'<img src="{png}" alt="{title}" loading="lazy"><p>{html.escape(row["caption"])}</p></article>')
            label = directory[3:].replace('_', ' ').title()
            sections.append(f'<details><summary>{label} ({len(rows)})</summary><div class="figures">{"".join(figures)}</div></details>')
        original = ''.join(f'<li><a href="{html.escape(url, quote=True)}">{html.escape(name)}</a></li>'
                           for name, url in self.originals)
        data = json.dumps(self.graphs, allow_nan=False).replace('<', '\\u003c')
        return HTML.replace('@@GRAPH_INDEX@@', data).replace('@@FIGURES@@', ''.join(sections)).replace('@@ORIGINALS@@', original)


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Graph02 figure catalog</title>
<style>
:root{color:#192d3d;background:#f5f7f9;font:16px system-ui,sans-serif}body{margin:0}
main{max-width:1160px;margin:auto;padding:2.2rem 1.25rem}header{border-bottom:2px solid #1b607f}
h1{font-size:2.4rem;margin:0}h2{font-size:1.35rem}a{color:#005d8c}section{margin-top:2rem}
.controls{display:flex;gap:.75rem;flex-wrap:wrap}label{font-size:.82rem;display:grid;gap:.25rem}
select,button{font:inherit;padding:.4rem;border:1px solid #8397a9;border-radius:4px;background:white;color:#192d3d}
.graph{background:white;border:1px solid #c9d6df;margin:.7rem 0;padding:.5rem}
canvas{width:100%;height:480px;display:block;touch-action:none}#details{min-height:2.4rem;padding:.4rem}
details{border-top:1px solid #c9d6df;padding:.8rem 0}summary{cursor:pointer;font-weight:650}
.figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:1rem;margin-top:.75rem}
article{padding:1rem;background:white;border:1px solid #d3dee6}article h3{display:inline;margin-right:1rem}
article img{display:block;width:100%;margin-top:.55rem}article p{font-size:.86rem;line-height:1.45}
small{color:#4a6070}
</style></head><body><main>
<header><h1>Graph02 figure catalog</h1><p>Restricted internal use. Review figures before any disclosure.</p></header>
<section id="explorer"><h2>Mapper explorer</h2>
<div class="controls" id="filters"></div>
<div class="controls"><label>Experiment<select id="experiment"></select></label>
<label>View<select id="view"><option value="nerve">Nerve graph</option><option value="lens">Lens overlay</option></select></label>
<label>Color<select id="color"></select></label><button id="reset" type="button">Reset view</button></div>
<p id="status" role="status"></p><small>Scroll to zoom, drag to pan, and select a node for its neighbors and overlap. Gray crosses in the lens indicate uncovered patients.</small>
<div class="graph"><canvas id="graph" aria-label="Interactive Mapper graph"></canvas><div id="details" aria-live="polite"></div></div>
</section>
<section><h2>Figures and supplements</h2><p><a href="figure_manifest.csv">Figure manifest</a> · <a href="02_visualization_summary.md">Visualization summary</a></p>@@FIGURES@@</section>
<section><details><summary>Original figures in source directories</summary><ul>@@ORIGINALS@@</ul></details></section>
<script>
'use strict';
const records = @@GRAPH_INDEX@@;
const fields = ['representation', 'method', 'panel', 'draw', 'cohort'];
const by = id => document.getElementById(id);
const canvas = by('graph'), ctx = canvas.getContext('2d');
let graph, zoom = 1, offset = [0, 0], pick = null, screen = [], drag, request = 0;
const options = (el, items) => el.replaceChildren(...items.map(([value, label]) => new Option(label, value)));
for (const field of fields) {
  const label = document.createElement('label');
  label.textContent = field[0].toUpperCase() + field.slice(1);
  const input = document.createElement('select');
  input.id = field;
  options(input, [['', 'All'], ...[...new Set(records.map(r => String(r[field])))].sort().map(x => [x,x])]);
  label.append(input);
  by('filters').append(label);
  input.onchange = filter;
}
function filter() {
  const prior = by('experiment').value;
  const live = records.filter(r => fields.every(f => !by(f).value || by(f).value === String(r[f])));
  options(by('experiment'), live.map(r => [r.id, r.title]));
  if (live.some(r => r.id === prior)) by('experiment').value = prior;
  load();
}
async function load() {
  const generation = ++request;
  graph = null; reset();
  const record = records.find(r => r.id === by('experiment').value);
  if (!record) { by('status').textContent = 'No validated graph matches the filters.'; return; }
  options(by('color'), [['', 'Community'], ...record.colors.map(x => [x,x])]);
  if (location.protocol === 'file:') {
    by('status').textContent = 'The PNG/PDF catalog is available below. Use authorized local HTTP for interactive graphs.';
    return;
  }
  try {
    const response = await fetch(record.path);
    if (!response.ok) throw Error('Unavailable');
    const data = await response.json();
    if (generation !== request) return;
    graph = data;
    by('status').textContent = record.title + ' · Covered ' + record.covered + '/' + record.n +
      ' · Valid hard ' + record.hard + ' · ' + data.nodes.length + ' nodes · ' + data.edges.length +
      ' edges · ' + record.supported + ' supported communities';
    redraw();
  } catch (err) {
    if (generation === request) by('status').textContent = 'Could not load this graph. Its PNG/PDF remains available in the catalog.';
  }
}
function reset() { zoom = 1; offset = [0,0]; pick = null; by('details').textContent = ''; redraw(); }
function redraw() {
  const w = canvas.clientWidth, h = canvas.clientHeight, d = devicePixelRatio || 1;
  canvas.width = w * d; canvas.height = h * d; ctx.scale(d,d);
  screen = [];
  if (!graph) return;
  const view = by('view').value, shade = by('color').value;
  const points = graph.nodes.map(n => n[view]);
  if (view === 'lens') points.push(...graph.markers.map(r => r.slice(0,2)));
  if (!points.length) return;
  const xs = points.map(p=>p[0]), ys = points.map(p=>p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const scale = Math.min((w-60)/Math.max(x1-x0, .001), (h-60)/Math.max(y1-y0,.001)) * zoom;
  const xy = (x,y) => [w/2 + offset[0] + (x-(x0+x1)/2)*scale, h/2 + offset[1] - (y-(y0+y1)/2)*scale];
  function line(a,b,color,weight) {
    ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.strokeStyle=color;ctx.lineWidth=weight;ctx.stroke();
  }
  function dot(point,r,color,stroke) {
    ctx.beginPath();ctx.arc(...point,r,0,2*Math.PI);ctx.fillStyle=color;ctx.fill();
    if (stroke) { ctx.strokeStyle=stroke;ctx.lineWidth=1;ctx.stroke(); }
  }
  if (view === 'lens') for (const [a,b,color,cross] of graph.markers) {
    const [x,y] = xy(a,b);
    if (cross) {
      line([x-2,y-2],[x+2,y+2],'#A6ADB6',1);line([x-2,y+2],[x+2,y-2],'#A6ADB6',1);
    } else dot([x,y],2,color+'70');
  }
  screen = graph.nodes.map(n => xy(...n[view]));
  for (const [a,b,n] of graph.edges) line(screen[a],screen[b],a===pick || b===pick ? '#253f53' : '#738392', Math.max(.6, n*@@EDGE@@));
  graph.nodes.forEach((node,i) => {
    const value = node.support[shade];
    const color = !shade ? node.color : value == null ? '#A6ADB6' : 'hsl(207 70% '+(92-62*value)+'%)';
    dot(screen[i],Math.sqrt(node.n*@@AREA@@/Math.PI),color,i===pick?'#101c25':'#fff');
  });
}
function inspect(event, selected) {
  if (!graph || !screen.length) return;
  const rect = canvas.getBoundingClientRect(), x = event.clientX-rect.left, y = event.clientY-rect.top;
  let nearest = null, min = Infinity;
  screen.forEach(([a,b],i) => {
    const distance = Math.hypot(x-a,y-b);
    if (distance < min && distance <= Math.max(8,Math.sqrt(graph.nodes[i].n*@@AREA@@/Math.PI))) { nearest=i;min=distance; }
  });
  if (selected) { pick = nearest; redraw(); }
  const active = nearest ?? pick;
  if (active === null) { by('details').textContent = ''; return; }
  const node = graph.nodes[active], shade = by('color').value || 'Clinical domains';
  const neighbors = graph.edges.filter(([a,b]) => a===active || b===active)
    .map(([a,b,n]) => 'node '+((a===active?b:a)+1)+' ('+n+' shared)');
  const support = node.support[shade];
  by('details').textContent = 'Node '+(active+1)+' · '+node.n+' patients · '+node.local+
    (node.matched ? ' → '+node.matched : '')+(node.jaccard==null ? '' : ' · J='+node.jaccard.toFixed(3))+
    ' · '+shade+' median '+(support==null?'NA':(100*support).toFixed(1)+'%')+
    ' · Neighbors '+(neighbors.join(', ') || 'none');
}
canvas.onpointerdown = e => { drag = [e.clientX,e.clientY,...offset]; canvas.setPointerCapture(e.pointerId); };
canvas.onpointermove = e => {
  if (drag && e.buttons) { offset = [drag[2]+e.clientX-drag[0], drag[3]+e.clientY-drag[1]]; redraw(); }
  else inspect(e,false);
};
canvas.onpointerup = e => {
  if (drag && Math.hypot(e.clientX-drag[0],e.clientY-drag[1])<4) inspect(e,true);
  drag = null;
};
canvas.addEventListener('wheel', e => {
  e.preventDefault(); zoom = Math.max(.25,Math.min(10, zoom*Math.exp(-e.deltaY*.001))); redraw();
},{passive:false});
by('experiment').onchange = load;
by('view').onchange = reset;
by('color').onchange = redraw;
by('reset').onclick = reset;
new ResizeObserver(redraw).observe(canvas);
filter();
</script></main></body></html>""".replace('@@EDGE@@', str(EDGE_WIDTH)).replace('@@AREA@@', str(NODE_AREA))
