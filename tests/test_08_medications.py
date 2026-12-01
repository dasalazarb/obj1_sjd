import json
import os
import pandas as pd
import pytest
from medications_synthetic import sources,producer
from src.block_A._internal._08_build_medications.contracts import COLUMNS,KEYS


def test_full_pipeline_without_step10_preserves_all_documents(tmp_path):
    args,spine=sources(tmp_path);qc=producer().run(args)
    features=pd.read_parquet(args.output)
    assert len(features)==len(spine) and features[KEYS].equals(spine[KEYS])
    first=features.iloc[0]
    assert first[COLUMNS[0]]=='hydroxychloroquine'
    assert 'rituximab' in first[COLUMNS[2]] and 'rituximab' in first[COLUMNS[3]]
    assert pd.isna(first[COLUMNS[5]])
    assert 'unknown synthetic product' not in str(first[COLUMNS[4]])
    assert features.iloc[2][COLUMNS].isna().all()
    assert not any(c.startswith(('meddoc__','medprox__','medcand__')) for c in features)
    restricted=args.audit_root/'restricted'
    catalog=pd.read_parquet(restricted/'08_medication_documentation_long.parquet')
    links=pd.read_parquet(restricted/'08_medication_candidate_episode_links.parquet')
    ctdb=catalog.loc[catalog.source_kind.eq('CTDB')]
    assert 'must not assign to a slot' in ctdb.unassigned_visit_doses_json.iloc[0]
    assert ctdb.dose_slot_mapping.eq('unassigned_not_inferred').all()
    assert len(catalog)==15  # all protocol rows, plus original CTDB report
    assert not links.duplicated(KEYS+['documentation_record_id']).any()
    unresolved=pd.read_parquet(restricted/'08_medication_unresolved_name_review.parquet')
    assert unresolved.medication_name.str.contains('unknown synthetic product').any()
    assert unresolved.canonical_medication_name.eq('').all()
    assert not features[COLUMNS].fillna('').astype(str).apply(lambda x:x.str.contains('unknown synthetic product')).any().any()
    ritux=links.loc[links.medication_name.eq('rituximab')]
    assert ritux.matching_reference_kinds.str.contains('order_end').any()
    assert 'MRN' not in catalog and 'Subject Name' not in catalog
    assert catalog.possible_cross_protocol_reexport.fillna(False).any()
    assert qc['date_parsing']['order_start']['unsupported_format:']==2
    undated=pd.read_parquet(restricted/'08_medication_unassigned.parquet')
    assert undated.medication_name.str.contains('undated synthetic product').any()
    assert qc['confirmed_medication_exposure'] is False
    assert qc['analytic_names_only_validated_canonical'] is True
    assert os.stat(restricted).st_mode & 0o777 == 0o700
    assert all(os.stat(p).st_mode & 0o777 == 0o600 for p in restricted.iterdir() if p.is_file() and p.name!='.pseudonym_key')
    assert os.stat(args.output).st_mode & 0o777 == 0o600
    csv_output=args.output.with_suffix('.csv')
    assert csv_output.is_file()
    assert os.stat(csv_output).st_mode & 0o777 == 0o600
    csv=pd.read_csv(csv_output,dtype='string',keep_default_na=False)
    assert csv.equals(features.fillna('').astype('string'))
    for name in ('08_medication_documentation_long','08_medication_candidate_episode_links',
                 '08_medication_unassigned','08_medication_unresolved_name_review'):
        csv_path=restricted/(name+'.csv')
        assert csv_path.is_file() and os.stat(csv_path).st_mode & 0o777 == 0o600
        assert len(pd.read_csv(csv_path))==len(pd.read_parquet(restricted/(name+'.parquet')))
    qc_csv=pd.read_csv(args.audit_root/'08_medication_publication_qc.csv')
    assert {'metric','value'} == set(qc_csv.columns)
    assert 'n_btris' in set(qc_csv.metric)
    assert 'n_source_rows_by_protocol.11D' in set(qc_csv.metric)



def test_dry_run_no_writes_and_missing_key_fails(tmp_path):
    args,_=sources(tmp_path);args.dry_run=True
    assert producer().run(args)['status']=='validated_dry_run_no_publication'
    assert not args.output.parent.exists()
    args.pseudonym_key.unlink()
    with pytest.raises(FileNotFoundError,match='HMAC'):producer().run(args)
    assert not args.pseudonym_key.exists()


def test_reuse_checks_inputs_code_key_and_rebuild_is_deterministic(tmp_path):
    args,_=sources(tmp_path);module=producer();module.run(args)
    original=args.output.read_bytes()
    args.reuse_validated_inputs=True
    assert module.run(args)['status']=='validated_reuse'
    original_key=args.pseudonym_key.read_bytes()
    args.pseudonym_key.write_bytes(b'changed-synthetic-key'+b'x'*32)
    with pytest.raises(ValueError,match='key changed'):module.run(args)
    args.pseudonym_key.write_bytes(original_key)
    args.reuse_validated_inputs=False;args.force_rebuild=True
    module.run(args)
    assert args.output.read_bytes()==original  # analytic names don't expose key-dependent tokens


def test_default_rerun_reuses_and_rebuilds_changed_inputs(tmp_path):
    from src.block_A._internal._08_build_medications.persistence import manifest_path
    args, _ = sources(tmp_path)
    module = producer()
    assert module.run(args)['status'] == 'published'
    assert module.run(args)['status'] == 'validated_reuse'
    before = args.output.read_bytes()
    args.cohort.write_text(args.cohort.read_text() + '\n')
    assert module.run(args)['status'] == 'published'
    assert args.output.read_bytes() == before
    generations = args.audit_root / 'restricted' / 'generations'
    assert any((p / '08_previous_episode_features.parquet').is_file()
               for p in generations.iterdir())
    assert manifest_path(args.output).exists()


@pytest.mark.parametrize('failure',['ctdb_patient','source_collision','spine_missing','upstream_overwrite'])
def test_identity_and_source_safety_fail_closed(tmp_path,failure):
    args,spine=sources(tmp_path)
    if failure=='ctdb_patient':
        path=args.eda_root/'data_intermediate/clinical_episode_row_map.parquet'
        frame=pd.read_parquet(path);frame.loc[0,'patient_id']='SYNTHETIC_B';frame.to_parquet(path,index=False)
    elif failure=='source_collision':
        path=args.cohort;frame=pd.read_csv(path);frame.loc[len(frame)]={'patient_id':'SYNTHETIC_A'};frame.to_csv(path,index=False)
    elif failure=='spine_missing':
        spine.iloc[:-1].to_parquet(args.spine,index=False)
    else:
        args.output=args.spine
    with pytest.raises(ValueError):producer().run(args)
    assert not (args.audit_root/'08_medication_publication_qc.json').exists()


def test_unmapped_ingredient_and_free_text_sanitization():
    from src.block_A._internal._08_build_medications.episode_features import review_name, canonical_name
    assert review_name('unmapped','New synthetic compound','unmapped')=='new synthetic compound'
    assert canonical_name('unmapped','unmapped') == ''
    assert canonical_name('rituximab','candidate_review') == ''
    assert canonical_name('rituximab','high_exact') == 'rituximab'
    assert review_name('','Please contact research nurse@example.invalid','unmapped')==''


def test_archived_orchestrator_is_disabled(tmp_path):
    import subprocess,sys
    from medications_synthetic import ROOT
    script=ROOT/'src/block_A/audit/08_medications/legacy/08_rebuild_full_source_pipeline.py'
    result=subprocess.run([sys.executable,str(script),'--audit-root',str(tmp_path)],text=True,capture_output=True)
    assert result.returncode!=0 and 'Archived orchestrator' in result.stderr
    assert not list(tmp_path.iterdir())
