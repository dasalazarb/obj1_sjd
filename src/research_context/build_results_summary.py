#!/usr/bin/env python3
"""Export explicitly mapped aggregate CSVs into a restricted result registry."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

FIELDS = 'experiment_id,run_id,dataset_version,scenario,seed,n_patients,n_episodes,metric_name,metric_value,metric_unit,denominator,status,evidence_reference,git_commit,disclosure_status'.split(',')
EXTRA = 'manuscript_section,estimand,time_origin,stratum,ci_lower,ci_upper,confidence_level,p_value,q_value,source_sha256,source_row,review_status'.split(',')
KEY = ['experiment_id','run_id','dataset_version','scenario','seed','metric_name','estimand','time_origin','stratum']

def build(root, spec):
    rows, seen = [], set()
    for item in spec['sources']:
        if item.get('aggregate_only') is not True:
            raise ValueError('Explicit aggregate-only declaration required')
        path = (root / item['path']).resolve()
        if not path.is_relative_to(root) or path.suffix != '.csv':
            raise ValueError('Source must be a CSV inside authorized root')
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != item['sha256']:
            raise ValueError('Source checksum mismatch')
        constants, columns = item['constants'], item['columns']
        mapped = set(constants) | set(columns)
        if set(constants) & set(columns) or mapped - set(FIELDS + EXTRA):
            raise ValueError('Ambiguous or unknown mapping')
        if {'source_sha256','source_row','disclosure_status'} & mapped:
            raise ValueError('Reserved fields')
        with path.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames) or not (set(columns.values()) | set(item.get('where', {}))) <= set(reader.fieldnames):
                raise ValueError('Source schema mismatch')
            for i, raw in enumerate(reader, 2):
                if None in raw or None in raw.values():
                    raise ValueError('Malformed CSV row')
                if any(raw[k] != str(v) for k,v in item.get('where', {}).items()):
                    continue
                row = {k: str(v) for k,v in constants.items()}
                row.update({k:raw[v] for k,v in columns.items()})
                row.update(source_sha256=sha, source_row=str(i), disclosure_status='restricted')
                for k in ['experiment_id','run_id','dataset_version','scenario','metric_name','metric_unit','status','evidence_reference','git_commit','estimand','time_origin','review_status']:
                    if not row.get(k):
                        raise ValueError('Missing required field: '+k)
                if row['status'] not in {'estimated','non_estimable','failed','blocked'}:
                    raise ValueError('Unknown estimation status')
                if row['status']=='estimated' and not row.get('metric_value'):
                    raise ValueError('Estimated result lacks value')
                if row['status']!='estimated' and row.get('metric_value'):
                    raise ValueError('Non-estimated result has value')
                for k in ['metric_value','ci_lower','ci_upper','confidence_level','p_value','q_value']:
                    if row.get(k):
                        v=float(row[k])
                        if not math.isfinite(v) or (k in {'p_value','q_value','confidence_level'} and not 0<=v<=1):
                            raise ValueError('Invalid numeric field: '+k)
                for k in ['n_patients','n_episodes']:
                    if row.get(k) and int(row[k])<0:
                        raise ValueError('Negative count')
                if row.get('ci_lower') and row.get('ci_upper') and float(row['ci_lower'])>float(row['ci_upper']):
                    raise ValueError('Reversed interval')
                key=tuple(row.get(k,'') for k in KEY)
                if key in seen:
                    raise ValueError('Duplicate result identity')
                seen.add(key); rows.append(row)
    return sorted(rows,key=lambda r:tuple(r.get(k,'') for k in KEY))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); root=a.root.resolve(); out=a.output.resolve()
    if not out.is_relative_to(root) or any((parent/'.git').exists() for parent in [out.parent,*out.parents]):
        p.error('Restricted output must be inside authorized root and outside Git worktrees')
    if out.exists():
        p.error('Output exists; use a new versioned filename')
    rows=build(root,json.loads(a.spec.read_text()))
    if not rows:
        p.error('No mapped rows; no output written')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',newline='',encoding='utf-8',dir=out.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            w=csv.DictWriter(f,fieldnames=FIELDS+EXTRA);w.writeheader();w.writerows(rows)
            f.flush();os.fsync(f.fileno());os.link(tmp,out)
        finally:
            tmp.unlink(missing_ok=True)
    print(f'Exported {len(rows)} restricted registry rows')

if __name__=='__main__':
    main()
