"""Graph02 profile selection, run isolation, and reproducible smoke inputs."""
from argparse import ArgumentParser
from contextlib import nullcontext
from copy import deepcopy
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import common
from .._pipeline import config_path, digest, git_commit, output_lock
from .s02_contracts import MANIFEST, resolve_sources, validate_release
from .s02_reconstruction_data import fingerprint
from .s02_reconstruction_run import (
    DEFAULT_CONFIG, MANIFEST as RECONSTRUCTION_MANIFEST, STAGES, dependency_versions, load_protocol,
)


def add_arguments(parser: ArgumentParser):
    parser.add_argument('--profile', choices=('smoke','screen','full'), help='Run the versioned reconstruction protocol')
    parser.add_argument('--config', type=Path, help='Reconstruction protocol YAML')
    parser.add_argument('--stage', choices=STAGES, default='release', help='Run through the selected protocol stage')
    parser.add_argument('--seed', type=int, help='Override the reconstruction profile seed')
    parser.add_argument('--input', type=Path, help='Explicit harmonized episode Parquet')
    parser.add_argument('--resume', action='store_true', help='Verify an existing release or resume cached refits')
    parser.add_argument('--synthetic', action='store_true', help='Generate synthetic inputs for the smoke profile')
    parser.add_argument('--workers', type=int, default=1, choices=[1], help='Workers per process (one; use separate HPC jobs)')


def synthetic_config(cfg, directory):
    """Generate a known mixed/missing fixture through the same Pharma00 contract."""
    cfg.pop('_semantic_source',None)
    cfg['analysis']['mode'] = 'exploratory'
    graph = Path(__file__).parents[1]
    rng = np.random.default_rng(919)
    n = 42
    signal = np.repeat([-1.,1.],n//2)
    latent = lambda scale: signal*scale+rng.normal(size=n)
    anchor = pd.Timestamp('2020-01-01')
    baseline = pd.DataFrame(dict(
        patient_id=[f'fixture_{i}' for i in range(n)],
        clinical_episode_id=[f'baseline_{i}' for i in range(n)],
        clinical_anchor_date=anchor,clinical_baseline_date=anchor,
        clinical_visit_number=1,clinical_visit=True,is_clinical_baseline=True,
        essdai__total=4+latent(1.),esspri__total=4+latent(.6),
        pro__sf36_pcs=45+3*latent(1.2),pro__sf36_mcs=50+3*latent(.8),
        pro__fixture_category=rng.choice(['alpha','beta','gamma'],size=n),
        lab__albumin__value=4+.25*latent(.9),lab__hemoglobin__value=12+.7*latent(.7),
        ext__ocular_schirmer_min=np.maximum(0,9+3*latent(.8)),
        demo__age_at_baseline=48+7*latent(.5),demo__protocol=['protocol_a','protocol_b']*(n//2),
        demo__sex=['female','male','female']*(n//3),pop__status=['Pop1','Pop2','Pop3']*(n//3),
    ))
    for feature in ['lab__albumin__value','lab__hemoglobin__value','pro__sf36_pcs','ext__ocular_schirmer_min','demo__sex','pro__fixture_category']:
        baseline.loc[rng.choice(n,size=5,replace=False),feature] = np.nan
    follow = baseline.copy()
    follow['clinical_episode_id'] = 'follow_'+follow.clinical_episode_id
    follow['clinical_anchor_date'] = anchor+pd.Timedelta(days=350)
    follow['clinical_visit_number'] = 2
    follow['is_clinical_baseline'] = False
    for feature in ['lab__albumin__value','lab__hemoglobin__value','pro__sf36_pcs']:
        follow.loc[rng.choice(n,size=7,replace=False),feature] = np.nan
    source = directory/'synthetic.parquet'
    pd.concat([baseline,follow],ignore_index=True).to_parquet(source,index=False)
    profile_source = graph.parent/'pharma/00_profile_labs.py'
    spec = importlib.util.spec_from_file_location('graph02_synthetic_pharma',profile_source)
    pharma = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pharma)
    profile = directory/'pharma'/'00_pharma_lab_profile.csv'
    pharma.run(pharma.parse_args(['--integrated',str(source),'--output',str(profile)]))
    cfg['paths'].update(integrated=str(source), pharma_candidates=str(profile.with_name(pharma.GRAPH_CANDIDATES_NAME)),
                        baseline_metrics=str(directory/'unused.csv'))
    for name in ('canonical','sensitivity'):
        cfg[name]['feature_metadata']['pro__fixture_category'] = {
            'encoding':'nominal','categories':['alpha','beta','gamma']}
        cfg[name]['mapper'].update(n_cubes=2,perc_overlap=.5,min_samples=2,minimum_node_support=2)
        cfg[name]['community_detection']['minimum_patients'] = 2
    cfg['clinical_domains']['features'].append(dict(source_column='pro__fixture_category',
        semantic_feature_id='pro__fixture_category',family='PRO',clinical_domain='D06',
        subdomain='SF36_DOMAINS',role='discovery_candidate',approval='pending',
        temporal_validity='baseline',unit='category',missingness_origin='synthetic_fixture',
        release_id='synthetic_fixture'))
    # With the fixture, collection opportunities and direct observation are known.
    features = ['lab__albumin__value','lab__hemoglobin__value','pro__sf36_pcs']
    evidence = []
    for i,row in baseline.iterrows():
        for feature in features:
            if pd.notna(row[feature]):
                reason, opportunity = 'OBSERVED',True
            elif feature=='lab__albumin__value' and i%2==0:
                reason, opportunity = 'PROTOCOL_DESIGN',False
            elif feature=='pro__sf36_pcs' and i%2==0:
                reason, opportunity = 'POTENTIALLY_INFORMATIVE',True
            else:
                reason, opportunity = 'INDETERMINATE',pd.NA
            evidence.append(dict(patient_id=row.patient_id,feature=feature,applicability='APPLICABLE',
                                  collection_opportunity=opportunity,missing_reason=reason))
    observation = directory/'observation.parquet'
    pd.DataFrame(evidence).to_parquet(observation,index=False)
    evidence = []
    for batch in (baseline,follow):
        for row in batch.itertuples(index=False,name=None):
            visit = dict(zip(batch.columns,row))
            for feature in features:
                evidence.append(dict(clinical_episode_id=visit['clinical_episode_id'],feature=feature,
                                     collection_opportunity=True,directly_observed=pd.notna(visit[feature])))
    temporal = directory/'temporal.parquet'
    pd.DataFrame(evidence).to_parquet(temporal,index=False)
    return source,observation,temporal


def source_fingerprints(cfg, sources, protocol):
    files = {**sources,**protocol.input}
    for role in ('baseline_metrics','lab_group_map','clinical_release'):
        files[role] = config_path(cfg['_path'],cfg['paths'][role])
    candidate_path = sources['pharma_candidates']
    files['pharma_selection_audit'] = candidate_path.with_name('00_pharma_graph_lab_selection_audit.csv')
    if not protocol.synthetic:
        files['pharma_summary'] = candidate_path.with_name('00_pharma_profile_summary.json')
    checksums = {p:digest(p) if p.is_file() else 'SOURCE_UNAVAILABLE' for p in set(files.values())}
    return {role:checksums[path] for role,path in files.items()}


def run_profile(cfg, args):
    from .s02_pipeline import run
    cfg = deepcopy(cfg)
    profile = args.profile or ('smoke' if args.synthetic else 'full')
    if args.synthetic and (profile!='smoke' or args.input):
        raise ValueError('SYNTHETIC_INPUT_REQUIRES_SMOKE_WITHOUT_EXPLICIT_INPUT')
    if profile=='smoke' and not args.input and not args.synthetic:
        args.synthetic = True
    stage = 'preflight' if args.preflight_only or args.dry_run else args.stage
    protocol = load_protocol(args.config or DEFAULT_CONFIG,profile=profile,seed=args.seed,stage=stage,
                             synthetic=args.synthetic,resume=args.resume)
    working = TemporaryDirectory(prefix='graph02-synthetic-') if protocol.synthetic else nullcontext()
    with working as scratch:
        if protocol.synthetic:
            source,observation,temporal = synthetic_config(cfg,Path(scratch))
            protocol.input.update(effective_path=source,observation_evidence=observation,temporal_evidence=temporal)
        elif args.input:
            protocol.input['effective_path'] = args.input.resolve()
        if path := protocol.input.get('effective_path'):
            cfg['paths']['integrated'] = str(path)
        source_path = common.resolve_effective_longitudinal_input(config_path(cfg['_path'],cfg['paths']['integrated']))
        if not source_path.is_file() and not cfg.get('_semantic_source'):
            raise FileNotFoundError('Graph02 requires the canonical Effective Parquet. Publish it in the authorized environment or supply --input and its matching Pharma00 profile.')
        sources = resolve_sources(cfg)
        protocol.source_hashes = source_fingerprints(cfg,sources,protocol)
        cfg['_reconstruction'] = protocol
        cfg['sensitivity']['random_seed'] = protocol.seed
        cfg['canonical']['random_seed'] = protocol.seed
        settings = cfg['experiments']
        from .s02_reconstruction_data import REPRESENTATIONS
        settings['final_representation_ids'] = list(REPRESENTATIONS)
        settings['final_subsampling_replicates'] = protocol.settings['subsamples']
        if profile!='full':
            for name in ['final_subsampling_replicates','secondary_subsampling_replicates','bootstrap_replicates',
                         'preflight_replicates','negative_control_replicates','comparator_replicates']:
                settings[name] = min(settings[name],protocol.settings['subsamples'])
            settings['observation_permutations'] = protocol.settings['permutations']
            settings['observation_cv_repeats'] = min(settings['observation_cv_repeats'],2)
            settings['minimum_success_fraction'] = min(.5,settings['minimum_success_fraction']) if protocol.synthetic else settings['minimum_success_fraction']
        root = (args.output_dir or common.PROJECT_ROOT/'outputs'/'graph02_reconstruction').resolve()
        folder = 'synthetic' if protocol.synthetic else 'clinical'
        relevant = Path(__file__).parent
        code = {p.name:digest(p) for p in sorted(relevant.glob('s02_*')) if p.is_file()}
        run_id = fingerprint(protocol.source_hashes,cfg['_config_sha256'],protocol.sha256,profile,
                             protocol.seed,git_commit(),code,dependency_versions())[:24]
        if protocol.resume:
            protocol.cache = root/folder/'.cache'/run_id
        destination = root/folder/profile/run_id/stage
        existing = destination/MANIFEST
        destination.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with output_lock(destination.parent), threadpool_limits(limits=args.workers):
            descriptor = destination/RECONSTRUCTION_MANIFEST
            if descriptor.exists():
                if not args.resume:
                    raise FileExistsError('Versioned Graph02 release already exists; use --resume or another output root')
                if existing.is_file():
                    validate_release(existing)
                    manifest = existing
                else:
                    import json
                    from .s02_contracts import safe_artifact
                    contents = json.loads(descriptor.read_text())
                    if contents.get('schema_version')!='graph02.reconstruction.v2' or not contents.get('sha256_by_artifact'):
                        raise ValueError('INVALID_GRAPH02_RECONSTRUCTION_DESCRIPTOR')
                    for artifact,expected in contents['sha256_by_artifact'].items():
                        if digest(safe_artifact(destination,artifact))!=expected:
                            raise ValueError('GRAPH02_RECONSTRUCTION_ARTIFACT_SHA_MISMATCH: '+artifact)
                    manifest = None
                print(f'Graph02 verified existing release: {descriptor}')
                return {'run_dir':destination,'manifest':manifest,'execution_status':'VERIFIED_EXISTING'}
            return run(cfg,root=destination,preflight_only=stage=='preflight')
