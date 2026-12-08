"""Offline report over disclosure-filtered aggregates."""
from html import escape
import json

from .d03_reference import focused

PANELS = (
    ('Availability by source and domain', 'missingness_audit', 'n_observed'),
    ('Geometry, observation masks and design', 'geometry_mask_association', 'value'),
    ('Held-out mask recovery', 'mask_prediction_cv', 'r2'),
    ('Artificial masking', 'artificial_masking_results', 'displacement_p50'),
    ('Gower pair and graph support', 'gower_pair_support_summary', 'n_pairs_valid'),
    ('Parallel analysis of the MFA spectrum', 'parallel_analysis', 'observed'),
    ('Direct graph null statistics', 'graph_null_statistics', 'observed'),
    ('Stability of MFA subspaces', 'subspace_stability', 'similarity'),
    ('Stability of patient neighborhoods', 'neighborhood_stability', 'p50'),
    ('Final evidence and gated contributions', 'dimension_evidence', 'p_adj'),
)


def report(tables, decision, minimum):
    data = {}
    for _, name, _ in PANELS:
        rows = []
        for row in tables.get(name, []):
            counts = [value for key, value in row.items() if isinstance(value, (float, int))
                      and (key == 'n' or key.startswith('n_') or key.isupper())]
            if any(0 < value < minimum for value in counts):
                continue
            if name == 'missingness_audit' and any(
                0 < row['n_cells'] - value < minimum for value in counts
            ):
                continue
            rows.append(row)
        data[name] = rows
    data['feature_contribution'] = [
        row for row in tables.get('feature_contribution', []) if row.get('n_observed', 0) >= minimum
        and row.get('level') in ('DOMAIN', 'GRAPH_AGGREGATE')]
    payload = json.dumps(focused.clean(data), ensure_ascii=True).replace('<', '\\u003c')
    states = {key: decision.get(key) for key in ('execution_status', 'status', 'gate1', 'gate2', 'gate3')}
    for key in ('gate2', 'gate3'):
        if isinstance(states[key], dict):
            states[key] = {rep: entry['status'] for rep, entry in states[key].items()}
    panels = ''.join(
        f'<section data-source="{table}" data-metric="{metric}"><h2>{escape(title)}</h2>'
        f'<p>Fuente: <code>{table}.csv</code>. Consulte el denominador y el estado de cada estimación.</p>'
        '<div class="plot"></div><div class="rows"></div></section>' for title, table, metric in PANELS)
    return f'''<!doctype html>
<html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Graph03A | Geometría clínica basal</title>
<style>
body{{margin:0;background:#f2f5f7;color:#182a3a;font:16px system-ui}}
main{{max-width:1100px;margin:auto;padding:32px}} h1,h2{{line-height:1.2}}
section,header{{background:white;padding:20px;margin:18px 0;border:1px solid #cbd6df;border-radius:10px}}
header{{background:#122c42;color:#fff}} label{{display:inline-block;margin:0 16px 8px 0}}
select{{display:block;padding:6px}} pre{{white-space:pre-wrap}} .rows{{overflow:auto;max-height:330px}}
table{{border-collapse:collapse;font-size:13px}} th,td{{padding:6px;border-bottom:1px solid #ddd;text-align:left}}
canvas{{width:100%;height:160px}} summary{{cursor:pointer}}
</style>
<main><header><h1>Graph03A · Geometría clínica basal</h1>
<p>Disponibilidad → null estructural → estabilidad → interpretación exploratoria</p>
<pre>{escape(json.dumps(states, ensure_ascii=False, indent=2))}</pre></header>
<p>Informe local de agregados. Requiere revisión institucional antes de compartir.
   Los intervalos del null Monte Carlo y las distribuciones de remuestreo tienen interpretaciones distintas.</p>
<nav aria-label="Filtros"></nav>{panels}</main>
<script type="application/json" id="data">{payload}</script>
<script>
const data = JSON.parse(document.querySelector('#data').textContent)
const filters = {{}}
const node = (tag, text, parent) => {{
  const t = document.createElement(tag); t.textContent = text; parent.append(t); return t
}}
for (const key of ['representation','method','k','null','experiment']) {{
  const values = [...new Set(Object.values(data).flat().map(r => r[key]).filter(x => x != null))]
  if (!values.length) continue
  const select = node('select','',node('label',key,document.querySelector('nav')))
  for (const v of ['Todos',...values]) node('option',v,select)
  filters[key] = select
  select.addEventListener('change', render)
}}
function render() {{
  for (const s of document.querySelectorAll('section')) {{
    const eligible = r => Object.entries(filters).every(([k, f]) => f.value === 'Todos' || r[k] == null || String(r[k]) === f.value)
    const rows = data[s.dataset.source].filter(eligible)
    const plot = s.querySelector('.plot'), target = s.querySelector('.rows')
    plot.replaceChildren(); target.replaceChildren()
    if (!rows.length) {{ node('p','Sin estimaciones visibles para estos filtros o esta fase.', target); continue }}
    const values = rows.map(r => r[s.dataset.metric]).filter(Number.isFinite)
    if (values.length) {{
      const canvas = node('canvas','',plot)
      canvas.width = 2000; canvas.height = 320
      canvas.setAttribute('role','img')
      canvas.setAttribute('aria-label',s.dataset.metric + ' · ' + values.length + ' valores')
      const ctx = canvas.getContext('2d')
      ctx.scale(2,2)
      ctx.fillStyle = '#fff'; ctx.fillRect(0,0,1000,160)
      const overlays = s.dataset.source === 'parallel_analysis' ? ['p95','envelope'] :
        s.dataset.source === 'graph_null_statistics' ? ['p50','p2.5','p97.5'] : []
      const range = rows.flatMap(r => overlays.map(k => r[k])).filter(Number.isFinite)
      let min = 0, max = 0
      for (const value of [...values,...range]) {{ min = Math.min(min,value); max = Math.max(max,value) }}
      const span = max-min || 1
      const y = v => 135 - (v-min)*120/span
      ctx.fillStyle = '#d4e1e8'; ctx.fillRect(60,y(0),930,1)
      const step = 930 / values.length
      for (let i=0;i<values.length;i++) {{
        ctx.fillStyle = plotted[i].selected_prefix === true ? '#a9552d' : values[i] >= 0 ? '#176777' : '#a9552d'
        ctx.fillRect(60+i*step,Math.min(y(0),y(values[i])),Math.max(1,step-1),Math.max(1,Math.abs(y(0)-y(values[i]))))
      }}
      for (const [index, key] of overlays.entries()) {{
        ctx.strokeStyle = ['#6659a8','#ba5833','#ba5833'][index]
        ctx.beginPath()
        let started = false
        for (const [i, row] of plotted.entries()) {{
          const value = row[key]
          if (!Number.isFinite(value)) {{ started = false; continue }}
          if (!started) ctx.moveTo(60+(i+.5)*step,y(value))
          else ctx.lineTo(60+(i+.5)*step,y(value))
          started = true
        }}
        ctx.stroke()
      }}
      ctx.fillStyle = '#182a3a'; ctx.font = '13px system-ui'
      ctx.fillText(max.toPrecision(3),2,20); ctx.fillText(min.toPrecision(3),2,139)
      canvas.title = s.dataset.metric + ' · n=' + values.length
      const download = node('button','Descargar PNG',plot)
      download.addEventListener('click', () => {{
        const link = document.createElement('a')
        link.download = s.dataset.source + '.png'
        link.href = canvas.toDataURL('image/png')
        link.click()
      }})
    }}
    const extra = s.dataset.source === 'dimension_evidence' ? data.feature_contribution.filter(eligible) : []
    const shown = [...rows,...extra].slice(0,100)
    const details = node('details','',target)
    node('summary',shown.length + ' de ' + (rows.length + extra.length) + ' filas visibles',details)
    const keys = [...new Set(shown.flatMap(Object.keys))]
    const table = node('table','',details), header = node('tr','',node('thead','',table))
    for (const k of keys) node('th',k,header)
    const body = node('tbody','',table)
    for (const r of shown) {{
      const tr = node('tr','',body)
      for (const k of keys) node('td',typeof r[k] === 'number' ? Number(r[k].toPrecision(5)) : r[k] ?? '',tr)
    }}
  }}
}}
render()
</script></html>'''
