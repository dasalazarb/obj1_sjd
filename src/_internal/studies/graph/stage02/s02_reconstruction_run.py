"""Run reconstruction and observation inside the existing Graph02 release."""
from dataclasses import dataclass, field
from copy import copy
from importlib.metadata import version
from itertools import combinations, product
from pathlib import Path
from platform import python_version
from time import monotonic
import json
import os
import subprocess
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import procrustes
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.studies.graph._pipeline import GRAPH, digest, git_commit, read_yaml, save_table, write_json
from . import s02_legacy as legacy
from .s02_mapper_engine import analyze
from .s02_native_completion import native_completion
from .s02_observation_geometry import (
    MASKS, ObservationProfile, distance_space, fuse_distance, geometric_comparison,
    mask_distance, mask_profile, observed_distance, validate_distance,
)
from .s02_reconstruction import METHODS, STOCHASTIC_METHODS, Reconstruction, TypedImputer, validate_completion
from .s02_reconstruction_data import (
    REPRESENTATIONS, NotEstimable, child_seed, encode_completed, fingerprint, select_panels,
    supported_columns, typed_panel,
)
from .s02_reconstruction_evaluation import (
    aggregate_metrics, benchmark, co_membership, robust_cores, valid_membership,
)
from .s02_representations import build_space
from .s02_resampling import match_sets, resample, comparison_budget, grouped_candidates
from .s02_parallel import ordered_map
from .s02_missingness_registry import NotEstimable as ResampleNotEstimable
from .s02_reporting import save_figure

MANIFEST = '02_release_manifest.json'
DEFAULT_CONFIG = GRAPH/'configs/reconstruction_02.yaml'
TABLES = {
    'attempts':'02_experiment_manifest.csv', 'features':'02_feature_manifest.csv',
    'missingness':'02_missingness_profile.csv', 'benchmark':'02_imputation_benchmark.csv',
    'diagnostics':'02_imputation_diagnostics.csv', 'dependence':'02_imputation_dependence.csv', 'geometry':'02_geometry_benchmark.csv',
    'representations':'02_representation_benchmark.csv', 'masks':'02_mask_sensitivity.csv',
    'coverage':'02_mapper_coverage.csv', 'stability':'02_community_stability.csv',
    'uncertainty':'02_patient_uncertainty.csv', 'controls':'02_negative_controls.csv',
    'ablations':'02_ablation_results.csv',
}
PARQUETS = {
    'membership':'02_patient_membership.parquet', 'consensus':'02_consensus_matrix.parquet',
    'support':'02_consensus_support.parquet', 'observed':'02_observation_mask.parquet',
    'imputed':'02_imputed_mask.parquet', 'hidden':'02_evaluation_mask.parquet',
    'mask_support':'02_observation_pair_support.parquet',
    'mask_denominators':'02_observation_denominators.parquet',
    'nodes':'02_mapper_nodes.parquet', 'edges':'02_mapper_edges.parquet', 'lens':'02_mapper_lens.parquet',
}
OWNED = {MANIFEST, *TABLES.values(), *PARQUETS.values()}
STAGES = ('preflight','diagnostics','reconstruction','representations','observation','stability','release')


def evaluate_attempt(build, mapper_config, store):
    """Compute without publishing; workers never mutate shared output tables."""
    started = monotonic()
    error_detail = ''
    space = geometry = mapped = None
    captured = []
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            space, geometry = build()
            if not np.isfinite(space.lens).all() or np.ptp(space.lens,axis=0).max()==0:
                raise NotEstimable('DEGENERATE_MAPPER_LENS')
            mapped = analyze(space,mapper_config,audit=store)
        reason = ''
        status = 'PASS'
    except (NotEstimable, ResampleNotEstimable, legacy.MappingError, legacy.BlockNotEstimable) as exc:
        reason = str(exc).split(':')[0] if str(exc) else type(exc).__name__
        if reason=='INACTIVE_NATIVE_FACTORIAL_COLUMN':
            error_detail = str(exc).partition(':')[2]
        status = 'NOT_ESTIMABLE'
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError, subprocess.SubprocessError) as exc:
        # Numerical support failures in the existing representations are
        # reported distinctly from an unexpected implementation exception.
        message = str(exc)
        data_gate = message.startswith(('GOWER_', 'FAMD_', 'FEWER_THAN_', 'CLINICAL_MATRIX_',
            'Representation lacks', 'No mixed source','Degenerate Mapper','S4 PCA','S3 PCA','NO_ELIGIBLE_'))
        reason = message.split(':')[0] if data_gate else type(exc).__name__
        if message.startswith('NATIVE_FACTORIAL_RUNNER_FAILED:'):
            reason = 'NATIVE_FACTORIAL_RUNNER_FAILED'
            error_detail = message.partition(':')[2]
        status = 'NOT_ESTIMABLE' if data_gate else 'FAILED'
    return (status,reason,error_detail,monotonic()-started,space,geometry,mapped,
            '|'.join(sorted({type(w.message).__name__ for w in captured})))


def equivalent_bundles(left, right):
    """Exact typed inputs, not just equal feature names or counts."""
    return all(getattr(left,name).equals(getattr(right,name)) for name in
               ('values','metadata','applicability','opportunity','reasons'))


def fusion_weights(method, mask, settings):
    if (method=='I0' and mask in {'B1','B2','B3'}) or (method=='I1' and mask=='B1'):
        return settings['lambda_grid']
    if method in {'I0','I1'} or mask in {'B2','B3'}:
        return [0.,*settings['priority_weights'],1.]
    return [0.] if mask=='B1' else []


@dataclass
class Protocol:
    profile: str
    settings: dict
    input: dict
    sha256: str
    seed: int
    stage: str = 'release'
    synthetic: bool = False
    resume: bool = False
    cache: Path | None = None
    source_hashes: dict = field(default_factory=dict)
    workers: int = 1

    def includes(self, stage):
        return STAGES.index(stage)<=STAGES.index(self.stage)


def dependency_versions():
    return {'python':python_version(),**{p:version(p) for p in
        ('numpy','pandas','scipy','scikit-learn','kmapper','pyarrow','threadpoolctl','joblib')}}


def load_protocol(path=DEFAULT_CONFIG, *, profile, seed=None, stage='release', synthetic=False, resume=False):
    path = Path(path).resolve()
    cfg = read_yaml(path)
    sections = ('support','imputation','observation','benchmark','stability','consensus')
    if (cfg.get('schema_version')!='graph02.reconstruction.v2' or profile not in cfg.get('profiles',{})
            or stage not in STAGES or any(not isinstance(cfg.get(s),dict) for s in sections)):
        raise ValueError('INVALID_GRAPH02_RECONSTRUCTION_SCHEMA')
    settings = {k:v for name in sections for k,v in cfg[name].items()}
    overrides = cfg['profiles'][profile]
    if set(overrides)-set(settings)-{'draws','mice_iterations','subsamples','permutations'}:
        raise ValueError('UNKNOWN_GRAPH02_PROFILE_KEY')
    settings.update(overrides)
    settings.setdefault('nmf_iterations', settings['low_rank_iterations'])
    settings.setdefault('nmf_projection_policy', 'ROW_ABSTAIN')
    settings.setdefault('famd_categorical_policy', 'NOMINAL_ONLY')
    for name in ('min_observations','min_class','outer_folds','inner_folds','mask_repeats','draws','mice_iterations',
                 'forest_trees','forest_iterations','forest_leaf','pmm_donors','max_predictors','knn_k','knn_min_donors',
                 'subsamples','permutations','low_rank_iterations','nmf_iterations','min_shared_domains','min_core_size',
                 'min_representations','minimum_match_patients'):
        if type(settings.get(name)) is not int or settings[name]<1:
            raise ValueError('INVALID_RECONSTRUCTION_SETTING_'+name.upper())
    if settings['nmf_projection_policy'] not in {'ROW_ABSTAIN','EXCLUDE_INCOMPATIBLE'} or settings['famd_categorical_policy'] not in {'NOMINAL_ONLY','NOMINAL_BINARY'}:
        raise ValueError('INVALID_RECONSTRUCTION_CATEGORICAL_OR_PROJECTION_POLICY')
    for name in ('min_fraction','min_shared_weight','knn_overlap','patient_fraction','match_jaccard',
                 'stable_threshold','min_availability','minimum_success_fraction','core_threshold','min_pair_support'):
        value = settings.get(name)
        if not isinstance(value,(int,float)) or not 0<value<=1:
            raise ValueError('INVALID_RECONSTRUCTION_SETTING_'+name.upper())
    for name in ('lambda_grid','priority_weights','observed_weight_sensitivity','mcar_rates','other_rates','low_rank_shrinkage'):
        grid = settings.get(name)
        if not isinstance(grid,list) or not grid or len(set(grid))!=len(grid) or not all(0<=x<=1 for x in grid):
            raise ValueError('INVALID_RECONSTRUCTION_GRID_'+name.upper())
    if not {0.,1.}<=set(settings['lambda_grid']) or settings['knn_min_donors']>settings['knn_k']:
        raise ValueError('INVALID_FUSION_ENDPOINTS_OR_KNN_SUPPORT')
    if type(settings['allow_unknown']) is not bool or min(settings['ridge'],settings['low_rank_tolerance'])<=0:
        raise ValueError('INVALID_RECONSTRUCTION_SOLVER_SETTINGS')
    if not settings['low_rank_ranks'] or any(type(x) is not int or x<1 for x in settings['low_rank_ranks']):
        raise ValueError('INVALID_LOWRANK_RANKS')
    windows = settings['temporal_windows_days']
    if len(windows)<2 or windows!=sorted(set(windows)):
        raise ValueError('INVALID_TEMPORAL_WINDOWS')
    inputs = cfg.get('input', {})
    if set(inputs)-{'effective_path','observation_evidence','temporal_evidence'}:
        raise ValueError('UNKNOWN_RECONSTRUCTION_INPUT_KEY')
    inputs = {k:(path.parent/v).resolve() for k,v in inputs.items() if v is not None}
    seed = cfg['seed'] if seed is None else seed
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError('INVALID_RECONSTRUCTION_SEED')
    return Protocol(profile,settings,inputs,digest(path),seed,stage,synthetic,resume)


def read_evidence(path, baseline, features):
    frame = pd.read_parquet(path)
    keys = ['patient_id', 'clinical_episode_id']
    expected = {*keys,'feature','applicability','collection_opportunity','missing_reason'}
    if set(frame)!=expected or frame[keys+['feature']].isna().any().any():
        raise ValueError('INVALID_EPISODE_OBSERVATION_EVIDENCE_SCHEMA')
    frame[keys] = frame[keys].astype('string')
    if frame.duplicated([*keys,'feature']).any():
        raise ValueError('DUPLICATE_EPISODE_OBSERVATION_EVIDENCE')
    frame = frame.merge(baseline[keys], on=keys, validate='many_to_one')
    return frame.loc[frame.feature.isin(features)].drop(columns='clinical_episode_id')


def attach_evidence(bundle, frame):
    if frame is None or frame.empty:
        return bundle
    from .s02_reconstruction_data import make_bundle
    data = {}
    for source, target in [('applicability','applicability'),('collection_opportunity','opportunity'),('missing_reason','reasons')]:
        pivot = frame.pivot(index='patient_id',columns='feature',values=source)
        current = getattr(bundle,target)
        aligned = pivot.reindex(index=current.index,columns=current.columns)
        if target=='opportunity':
            if not (aligned.isna() | aligned.isin([True,False])).all().all():
                raise ValueError('INVALID_COLLECTION_OPPORTUNITY')
            aligned = aligned.astype('boolean')
        data[target] = current.where(aligned.isna(),aligned)
    return make_bundle(bundle.values, bundle.metadata, **data)


def temporal_profile(path, master, baseline, features, windows):
    if path is None:
        return None
    evidence = pd.read_parquet(path)
    keys = ['clinical_episode_id','feature']
    flags = ['collection_opportunity','directly_observed']
    if set(evidence)!=set(keys+flags) or evidence[keys].isna().any().any() or evidence.duplicated(keys).any():
        raise ValueError('INVALID_TEMPORAL_EVIDENCE_SCHEMA')
    if not evidence[flags].isin([True,False]).all().all() or (evidence.directly_observed & ~evidence.collection_opportunity).any():
        raise ValueError('INVALID_TEMPORAL_EVIDENCE_FLAGS')
    visits = master.loc[master.clinical_visit.fillna(False),['patient_id','clinical_episode_id','clinical_anchor_date']].copy()
    if visits.clinical_episode_id.isna().any():
        raise ValueError('INVALID_CLINICAL_EPISODE_IDS')
    visits = visits.merge(baseline[['patient_id','clinical_anchor_date']].rename(columns={'clinical_anchor_date':'index_date'}),
                          on='patient_id',how='inner',validate='many_to_one')
    evidence = evidence.loc[evidence.feature.isin(features) & evidence.collection_opportunity].merge(
        visits,on='clinical_episode_id',how='inner',validate='many_to_one')
    days = (pd.to_datetime(evidence.clinical_anchor_date)-pd.to_datetime(evidence.index_date)).dt.days
    evidence['window'] = pd.cut(days,windows,right=True,include_lowest=True,labels=[f'{a}_{b}' for a,b in zip(windows,windows[1:])])
    index = pd.Index(baseline.patient_id,name='patient_id')
    if evidence.empty:
        return None
    evidence['patient_id'] = evidence.patient_id.astype(str)
    groups = evidence.groupby(['patient_id','feature','window'],observed=True).directly_observed
    den = groups.size().unstack(['feature','window']).reindex(index).fillna(0)
    num = groups.sum().unstack(['feature','window']).reindex_like(den).fillna(0)
    den.columns = num.columns = [f'{feature}/{window}' for feature,window in den]
    return ObservationProfile(num/den.where(den>0), den, 'VERIFIED_DIRECT_COLLECTION_BY_RELATIVE_WINDOW')


def concordance(left, right):
    a, _, _ = valid_membership(left)
    b, _, _ = valid_membership(right)
    common = np.isfinite(a) & np.isfinite(b)
    covered = left['covered'] & right['covered']
    union = left['covered'] | right['covered']
    eligible = common.sum()>=3 and np.unique(a[common]).size>1 and np.unique(b[common]).size>1
    return dict(n_common=int(common.sum()), n_jointly_covered=int(covered.sum()),
        joint_coverage=float(covered.mean()), coverage_jaccard=float(covered.sum()/union.sum()) if union.any() else np.nan,
        ari=adjusted_rand_score(a[common],b[common]) if eligible else np.nan,
        nmi=normalized_mutual_info_score(a[common],b[common]) if eligible else np.nan,
        comparison_status='PASS' if eligible else 'NOT_ESTIMABLE',
        comparison_reason='' if eligible else 'INSUFFICIENT_COMMON_SUPPORTED_ASSIGNMENTS_OR_CLASSES')


class ReconstructionStudy:
    def __init__(self, protocol, values, baseline, master, registry, manifest, family, config, lab_frame,
                 lab_groups, feature_to_lab, sources, pipeline_hash, preparation=None):
        self.protocol, self.settings = protocol, protocol.settings
        self.preparation = preparation
        self.values, self.baseline, self.registry, self.manifest = values,baseline,registry,manifest
        self.family, self.config = family, config
        self.lab_frame, self.lab_groups, self.feature_to_lab = lab_frame,lab_groups,feature_to_lab
        self.seed = protocol.seed
        self.ids = pd.Index(baseline.patient_id,name='patient_id')
        self.tables = {name:[] for name in (*TABLES,*PARQUETS)}
        self.source_hashes = protocol.source_hashes or {name:digest(path) for name,path in sources.items()}
        self.commit = git_commit()
        # Include working-tree module content so profile/cache keys also invalidate before a commit.
        module_root = Path(__file__).parent
        code_files = [*module_root.glob('s02_*'), *GRAPH.glob('_*.py')]
        self.code_sha = fingerprint([(p.name,digest(p)) for p in sorted(code_files) if p.is_file()])
        self.identity = fingerprint(self.source_hashes,pipeline_hash,protocol.sha256,protocol.profile,
                                    protocol.seed,self.code_sha,self.commit,dependency_versions())
        self.cohort = fingerprint(self.ids.tolist())
        panels = select_panels(values,family,config,manifest,registry)
        self.evidence = None
        if path := protocol.input.get('observation_evidence'):
            self.evidence = read_evidence(path,baseline,registry.source_column.unique())
        self.panels, self.raw, self.completed = self.prepare(self.ids, panels)
        self.temporal = temporal_profile(protocol.input.get('temporal_evidence'),master,baseline,
                                         self.raw['ALL'].values.columns,self.settings['temporal_windows_days'])
        self.results, self.controls = {}, {}
        self.topology = None

    def prepare(self, ids, panels=None):
        order = self.ids.get_indexer(ids)
        baseline = self.baseline.iloc[order].reset_index(drop=True)
        values = pd.DataFrame(self.values).iloc[order].reset_index(drop=True)
        if panels is None:
            panels = select_panels(dict(values),self.family,self.config,self.manifest,self.registry)
            if self.preparation is not None:
                chosen = self.preparation.training_catalogue(ids,self.settings['min_observations'])
                retained = set(self.registry.loc[self.registry.source_column.isin(chosen),'feature'])
                panels = {rep:tuple(name for name in cols if name in retained) for rep,cols in panels.items()}
        all_features = tuple(sorted(set().union(*map(set,panels.values()))))
        evidence = self.evidence
        if pd.Index(ids).has_duplicates:
            # Bootstrap multiplicities are training rows, never independent patient keys.
            baseline['patient_id'] = [f'draw_{i}' for i in range(len(ids))]
            if evidence is not None:
                aliases = pd.DataFrame(dict(patient_id=ids, alias=baseline.patient_id))
                evidence = aliases.merge(evidence,on='patient_id').drop(columns='patient_id').rename(columns={'alias':'patient_id'})
        raw = {'ALL':attach_evidence(typed_panel(values,self.registry,baseline,all_features), evidence)}
        for representation, features in panels.items():
            raw[representation] = raw['ALL'].project(features)
        shared = set.intersection(*(set(panels[r]) for r in REPRESENTATIONS))
        raw['COMMON'] = raw['ALL'].project(shared)
        complete = {k:b.slice(columns=supported_columns(b,self.settings)) for k,b in raw.items()}
        return panels,raw,complete

    @staticmethod
    def sources_for(bundle, features):
        wanted = set(features)
        return [source for source, meta in bundle.metadata.iterrows() if wanted.intersection(meta.encoded)]

    def selected(self, bundle, panel):
        covered = {name for features in bundle.metadata.encoded for name in features}
        return [column for column in panel if column in covered]

    def record(self, *, kind, status, reason='', **fields):
        key = {k:fields[k] for k in ('representation','method','panel','draw','mask','weight','fold','scenario','repeat',
             'fraction','replicate','parameter','control','ablation','resampling_method','design','diagnostic_budget','diagnostic_variant') if k in fields}
        feature_set = fields.get('feature_set_id')
        if not feature_set and fields.get('panel') in self.completed:
            feature_set = self.feature_id(self.completed[fields['panel']])
        row = dict(experiment_id=fingerprint(self.identity,self.cohort,kind,key,feature_set)[:24], kind=kind,
                   status=status, reason=reason, cohort_id=self.cohort, feature_set_id=feature_set,
                   n_eligible=len(self.ids), **{k:v for k,v in fields.items() if k!='feature_set_id'})
        self.tables['attempts'].append(row)
        return row

    @staticmethod
    def feature_id(bundle):
        return fingerprint([(name, row.kind, tuple(row.levels), tuple(row.encoded)) for name,row in bundle.metadata.iterrows()])

    def preflight(self):
        raw = self.raw['ALL']
        source_rows = self.registry.drop_duplicates('source_column').set_index('source_column')
        for panel,bundle in self.raw.items():
            if panel=='ALL':
                continue
            columns = set(self.completed[panel].values)
            fid = self.feature_id(self.completed[panel])
            for name, support in bundle.support().iterrows():
                meta = bundle.metadata.loc[name]
                source = source_rows.loc[name]
                self.tables['features'].append(dict(panel=panel,feature=name,feature_set_id=fid,
                    eligible=name in columns, reason='' if name in columns else 'COMMON_COMPLETENESS_OR_SUPPORT_GATE',
                    kind=meta.kind, family=meta.family, domain=meta.domain, role=meta.role, units=meta.units,
                    levels='|'.join(map(str,meta.levels)), technical_eligibility=source.get('technical_eligible'),
                    encoded='|'.join(meta.encoded), **support.to_dict()))
        recorded = {r['feature'] for r in self.tables['features']}
        for name,row in source_rows.iterrows():
            if name not in recorded:
                self.tables['features'].append(dict(panel='UPSTREAM',feature=name,eligible=False,
                    role=row.role, family=row.technical_family, domain=row.clinical_domain,
                    reason=row.exclusion_reason or 'NOT_SELECTED_BY_ACTIVE_PANELS'))
        protocol = self.baseline.get('demo__protocol')
        strata = [('ALL',np.ones(len(self.ids),bool))]
        if protocol is not None:
            for i, value in enumerate(sorted(protocol.dropna().astype(str).unique())):
                strata.append((f'PROTOCOL_{i}',protocol.astype('string').eq(value).fillna(False).to_numpy(bool)))
        if protocol is not None and protocol.isna().any():
            strata.append(('PROTOCOL_UNKNOWN',protocol.isna().to_numpy(bool)))
        if 'clinical_anchor_date' in self.baseline:
            era = pd.to_datetime(self.baseline.clinical_anchor_date,errors='coerce').dt.year//5*5
            for value in sorted(era.dropna().unique()):
                strata.append((f'CALENDAR_ERA_{int(value)}',era.eq(value).fillna(False).to_numpy(bool)))
            if era.isna().any():
                strata.append(('CALENDAR_ERA_UNKNOWN',era.isna().to_numpy(bool)))
        for label, mask in strata:
            sub = raw.slice(self.ids[mask])
            summary = sub.support()
            for field, groups in [('feature',{name:[name] for name in raw.values}),
                                  ('family',raw.metadata.groupby('family').groups),('domain',raw.metadata.groupby('domain').groups)]:
                counts = ['n_observed','n_eligible','n_not_applicable','n_unknown']
                for key,names in groups.items():
                    unseen = sub.reasons.loc[:,names].stack().value_counts()
                    row = summary.loc[names,counts].sum().to_dict()
                    self.tables['missingness'].append(dict(stratum=label,group_type=field,group=key,**row,
                       n_patients=len(sub.values), n_without_observation=row['n_eligible']-row['n_observed'],
                       n_opportunity_yes=int(sub.opportunity.loc[:,names].eq(True).fillna(False).to_numpy().sum()),
                       n_opportunity_no=int(sub.opportunity.loc[:,names].eq(False).fillna(False).to_numpy().sum()),
                       n_opportunity_unknown=int(sub.opportunity.loc[:,names].isna().to_numpy().sum()),
                       **{'reason_'+reason.lower():int(count) for reason,count in unseen.items()}))
        obs = raw.observed
        for name in raw.values:
            for i in range(len(self.ids)):
                self.tables['observed'].append(dict(patient_id=self.ids[i],feature=name,observed=bool(obs[name].iat[i]),
                    applicability=raw.applicability[name].iat[i],collection_opportunity=raw.opportunity[name].iat[i],
                    missing_reason=raw.reasons[name].iat[i]))
        self.record(kind='preflight',status='PASS',n_features=len(raw.values.columns),
                    n_processed=len(self.ids), reason='EFFECTIVE_AVAILABILITY_BASELINE_QC')

    def cached_completion(self, fit_id, bundle, method, draw, seed, rep, selected):
        def fit():
            return self.fit(bundle,method,draw,seed,rep,selected)

        cache = self.protocol.cache
        if cache is None:
            return fit()
        cache = cache/'reconstruction'
        cache.mkdir(parents=True,exist_ok=True,mode=0o700)
        key = fingerprint(self.identity,self.cohort,fit_id,seed)
        entry = cache/key
        descriptor = entry/'diagnostics.json'
        matrix = entry/'values.parquet'
        provenance = entry/'provenance.parquet'
        if entry.is_dir():
            try:
                envelope = json.loads(descriptor.read_text())
                saved = envelope['payload']
                if (fingerprint(saved)!=envelope['sha256'] or saved['key']!=key or
                        digest(matrix)!=saved['sha256'] or digest(provenance)!=saved['provenance_sha256']):
                    raise ValueError('RECONSTRUCTION_CACHE_CHECKSUM_MISMATCH')
                values = pd.read_parquet(matrix).astype(bundle.values.dtypes.to_dict())
                mask = validate_completion(bundle,values,bundle.eligible(self.settings['allow_unknown']))
                return Reconstruction(values,mask,saved['diagnostics'],pd.read_parquet(provenance),saved.get('state'))
            except (KeyError,ValueError,OSError):
                # Keep the invalid entry for audit and recompute from the inputs.
                entry = cache/(key+'.recovered')
                if entry.exists():
                    return fit()
        result = fit()
        with TemporaryDirectory(dir=cache,prefix='.completion-') as scratch:
            temporary = Path(scratch)/'entry'
            temporary.mkdir(mode=0o700)
            values = temporary/matrix.name
            result.values.to_parquet(values)
            values.chmod(0o600)
            trace = temporary/provenance.name
            result.provenance.to_parquet(trace)
            trace.chmod(0o600)
            diagnostic = temporary/descriptor.name
            from src.studies.graph._pipeline import json_safe
            payload = json_safe(dict(key=key,sha256=digest(values),provenance_sha256=digest(trace),diagnostics=result.diagnostics,state=result.state))
            write_json(diagnostic,dict(payload=payload,sha256=fingerprint(payload)))
            diagnostic.chmod(0o600)
            os.replace(temporary,entry)
        return result

    def fit(self, bundle, method, draw, seed, rep, selected, groups=None):
        if len(bundle.values.columns)<2:
            raise NotEstimable('FEWER_THAN_TWO_SUPPORTED_FEATURES')
        if method=='I5':
            from .s02_feature_registry import construct_weights
            return native_completion(bundle,rep,selected,self.family,self.lab_groups,self.feature_to_lab,
                                     self.settings,seed,weights=construct_weights(self.registry,selected))
        return TypedImputer(method,self.settings,seed,groups).fit(bundle).transform(bundle,draw=draw)

    def native_space(self, representation, bundle, result, panel, config=None):
        selected = self.selected(bundle,panel)
        encoded = encode_completed(bundle,result.values,selected)
        if len(selected)<2 or not np.isfinite(encoded.to_numpy()).all():
            raise NotEstimable('INCOMPLETE_TYPED_REPRESENTATION')
        if representation=='R1':
            if self.lab_frame.empty:
                raise NotEstimable('S4_MAPPING_NOT_AVAILABLE')
            legacy.validate_s4_mapping(dict(encoded),self.family,self.lab_frame,self.feature_to_lab,set(encoded),require_all=True)
        raw = encoded.copy()
        # For mixed spaces, pass the reconstructed source through the same
        # de-duplication, Gower and FAMD adapters as the historical reference.
        raw_sources = result.values
        space = build_space(representation,raw,self.family,config or self.config,self.registry,self.manifest,
                           raw_sources,self.lab_groups,self.feature_to_lab,retain_transform=representation=='R0')
        space.imputer_state = dict(parameters=result.state, encoding=bundle.metadata[['kind','encoded','encoding']].to_dict('index'))
        space.n_imputed = result.imputed_mask.sum(axis=1).to_numpy()
        return space

    def bundle_for(self, completed, representation, panel):
        return completed[representation] if panel=='NATIVE' else completed['COMMON']

    def attempt(self, kind, identity, build, *, reference=None, setting=None, store=True, evaluated=None):
        status,reason,error_detail,seconds,space,geometry,mapped,warning_names = (
            evaluate_attempt(build,setting or self.config,store) if evaluated is None else evaluated)
        row = self.record(kind=kind,status=status,reason=reason,seconds=seconds,**identity)
        if error_detail:
            row['error_detail'] = error_detail
        if status!='PASS':
            if store and kind in {'values','fusion','mask_only','observed_distance'}:
                self.tables['coverage'].extend(
                    dict(experiment_id=row['experiment_id'],patient_id=patient,eligible=True,
                         processed=False,covered=False,assigned=False,stable=False,reason=reason)
                    for patient in self.ids)
            return row,None
        row.update(n_processed=len(space.raw),n_features=len(space.features),
                   warnings=warning_names)
        hard, _, _ = valid_membership(mapped)
        summary = dict(n_processed=len(space.raw), n_features=len(space.features), n_covered=int(mapped['covered'].sum()),
            n_assigned=int(np.isfinite(hard).sum()), coverage_eligible=float(mapped['covered'].sum()/len(self.ids)),
            coverage_processed=float(mapped['covered'].mean()), n_nodes=len(mapped['nodes']),n_edges=mapped['nerve'].number_of_edges(),
            n_components=len(mapped['components']),n_communities=len(mapped['community_sets']))
        row.update(summary)
        if reference is not None:
            row.update(concordance(reference,mapped))
        eid = row['experiment_id']
        self.tables['geometry'].extend(dict(experiment_id=eid, reference='SELF_DISTANCE', metric=name,value=value)
                                       for name,value in geometry.items())
        if store:
            self.save_topology(eid,space,mapped)
            if self.topology is not None:
                rep = row['representation']
                treatment = self.results.get((rep,row.get('method'),'NATIVE',row.get('draw',0)))
                imputed = getattr(space,'n_imputed',None)
                if kind=='fusion' and treatment:
                    imputed = treatment[4].imputed_mask.sum(axis=1).to_numpy()
                sources = list(self.raw[rep].values) if kind.startswith('mask_only') or kind=='fusion' else None
                self.topology.capture(eid,space,mapped,representation=rep,method=row.get('method','MASK'),
                    panel=row['panel'],kind=kind,draw=row.get('draw',0),imputed=imputed,sources=sources,
                    **{k:v for k,v in identity.items() if k not in ('representation','method','panel','draw')})
        return row, (space,mapped)

    def save_topology(self, eid, space, mapped):
        hard, probabilities, soft = valid_membership(mapped)
        audit = {x['patient_index']:x['coverage_reason'] for x in mapped['coverage_audit']}
        for i, patient in enumerate(self.ids):
            self.tables['coverage'].append(dict(experiment_id=eid,patient_id=patient,
                eligible=True,processed=True,covered=bool(mapped['covered'][i]),
                assigned=bool(np.isfinite(hard[i])),stable=False,reason=audit.get(i,'unknown'),
                bridge=sum(i in group for group in mapped['nodes'].values())>1,
                tie=bool(mapped['ties'][i])))
            self.tables['lens'].append(dict(experiment_id=eid,patient_id=patient,
                                          lens_1=float(space.lens[i,0]),lens_2=float(space.lens[i,1])))
            if soft[i]:
                for c in np.flatnonzero(probabilities[i]>0):
                    self.tables['membership'].append(dict(experiment_id=eid,patient_id=patient,
                        community_id=int(c),probability=float(probabilities[i,c]),hard=bool(hard[i]==c),
                        assignment='AMBIGUOUS' if mapped['ties'][i] else 'SUPPORTED'))
        communities = {node:i for i,group in enumerate(mapped['communities']) for node in group}
        components = {node:i for i,group in enumerate(mapped['components']) for node in group}
        for node, members in mapped['nodes'].items():
            self.tables['nodes'].extend(dict(experiment_id=eid,node_id=node,patient_id=self.ids[i],
                node_support=len(members), community_id=communities[node], component=components[node],
                cover_cube=node.split('_')[0]) for i in sorted(members))
        for a,b,data in mapped['nerve'].edges(data=True):
            self.tables['edges'].append(dict(experiment_id=eid,source_node=a,target_node=b,
                weight=float(data['weight']),n_intersection=len(mapped['nodes'][a]&mapped['nodes'][b])))

    def compare_geometry(self, eid, space, reference, ref_id):
        self.tables['geometry'].extend(dict(experiment_id=eid, reference=ref_id, **row)
            for row in geometric_comparison(reference.distance,space.distance))
        if reference.lens.shape==space.lens.shape and np.ptp(reference.lens,axis=0).max()>0 and np.ptp(space.lens,axis=0).max()>0:
            _, _, disparity = procrustes(reference.lens,space.lens)
            self.tables['geometry'].append(dict(experiment_id=eid,reference=ref_id,metric='lens_procrustes_disparity',
                                                n_patients=len(space.lens),value=disparity))

    def benchmark(self, *, settings=None, methods=None, context=None):
        settings = self.settings if settings is None else settings
        context = {} if context is None else context
        if not self.completed['ALL'].values.shape[1]:
            self.record(kind='benchmark',status='NOT_ESTIMABLE',reason='NO_SUPPORTED_FEATURES')
            return
        worker = self.refit_worker()
        raw_all = self.raw['ALL']
        def fold_panels(train_ids, test_ids):
            if worker.preparation is None:
                _,train,complete = worker.prepare(train_ids)
                features = complete['ALL'].values.columns.intersection(raw_all.values.columns,sort=False)
                return train['ALL'].slice(columns=features), raw_all.slice(test_ids,features)
            from .s02_reconstruction_data import make_bundle
            from src.studies.graph._baseline_preparation import DISCRETE

            prep = worker.preparation
            features = prep.training_catalogue(train_ids,worker.settings['min_observations'])
            train = prep.candidate_values.loc[train_ids,features]
            test = prep.candidate_values.loc[test_ids,features]
            meta = []
            for name in features:
                spec = prep.candidate_specs[name]
                meta.append(dict(feature=name, kind=spec['kind'], family=spec['family'].upper(),
                    domain=spec['domain'], subdomain=spec['subdomain'],
                    construct=spec['construct'], role='discovery_candidate',
                    valid_lower=spec.get('lower'),valid_upper=spec.get('upper')))
            metadata = pd.DataFrame(meta,columns=['feature','kind','family','domain','subdomain','construct','role','valid_lower','valid_upper']).set_index('feature')

            def bundle_for(values, levels_from):
                mapped = metadata.copy()
                # Test levels are used only to validate actual observed values for scoring.
                mapped['levels'] = [tuple(sorted(levels_from[name].dropna().unique()))
                    if mapped.at[name,'kind'] in DISCRETE | {'binary','nominal'} else () for name in features]
                return attach_evidence(make_bundle(values,mapped),worker.evidence)

            return bundle_for(train,train), bundle_for(test,pd.concat([train,test]))
        metrics, diagnostics, attempts, masks, dependence = benchmark(
            self.raw['ALL'],settings,self.seed,fold_panels=fold_panels,workers=self.protocol.workers,methods=methods)
        self.tables['benchmark'].extend({**row, **context} for row in [*metrics,*aggregate_metrics(metrics)])
        self.tables['diagnostics'].extend({**row, **context} for row in diagnostics)
        self.tables['hidden'].extend({**row, **context} for row in masks)
        self.tables['dependence'].extend({**row, **context} for row in dependence)
        for row in attempts:
            self.record(**{**row, **context})

    def representations(self, historical):
        self.historical = historical
        cache = {}
        cache_inputs = {}
        worker = self.refit_worker()
        for rep, method, panel in product(REPRESENTATIONS,METHODS,('NATIVE','COMMON')):
            bundle = self.bundle_for(self.completed,rep,panel)
            raw_panel = self.bundle_for(self.raw,rep,panel)
            feature_id = self.feature_id(bundle)
            selected = self.selected(bundle,self.panels[rep])
            identity = dict(representation=rep,method=method,panel=panel,feature_set_id=feature_id)
            if method=='I5' and rep=='R3':
                row = self.record(kind='values',status='NOT_APPLICABLE',reason='GOWER_NOT_FACTORIAL',**identity,draw=0)
                self.tables['representations'].append(row)
                continue
            pending = {}
            total_draws = self.settings['draws'] if method in STOCHASTIC_METHODS else 1
            for draw in range(total_draws):
                if draw and method in {'I2','I4','I6'}:
                    previous = self.results.get((rep,method,panel,0))
                    if previous and not previous[4].provenance.eq('MARGINAL_ABB').any().any():
                        break
                fit_id = (feature_id,method,draw,rep if method=='I5' else '')
                seed = child_seed(self.seed,'values',*fit_id)
                context = {**identity,'draw':draw,'seed':seed,'n_features':len(bundle.values.columns),
                           'n_excluded_features':raw_panel.values.shape[1]-bundle.values.shape[1]}
                if not self.protocol.includes('representations'):
                    self.record(kind='values',status='PLANNED',reason='STAGE_BOUNDARY',**context)
                    continue

                if draw==1 and self.protocol.workers>1:
                    tasks = [((feature_id,method,d,rep if method=='I5' else ''),d)
                             for d in range(1,total_draws)]
                    tasks = [task for task in tasks if task[0] not in cache]
                    def complete(task):
                        key,d = task
                        started = monotonic()
                        try:
                            with warnings.catch_warnings(record=True) as captured:
                                warnings.simplefilter('always')
                                result = worker.cached_completion(key,bundle,method,d,
                                    child_seed(worker.seed,'values',*key),rep,selected)
                            return key,(result,monotonic()-started,
                                        tuple(sorted({type(w.message).__name__ for w in captured})))
                        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError,subprocess.SubprocessError):
                            # Re-enter the existing serial error-classification
                            # path for failed fits rather than lose their reason.
                            return key,None
                    pending.update(ordered_map(complete,tasks,self.protocol.workers,bounded=True))
                ready = pending.pop(fit_id,None)

                def build():
                    if fit_id in cache:
                        previous, previous_selected = cache_inputs[fit_id]
                        if not equivalent_bundles(previous,bundle) or (method=='I5' and previous_selected!=tuple(selected)):
                            raise ValueError('RECONSTRUCTION_CACHE_INPUT_MISMATCH')
                    if fit_id not in cache:
                        result = (ready[0] if ready is not None else
                                  self.cached_completion(fit_id,bundle,method,draw,seed,rep,selected))
                        cache[fit_id] = result
                        cache_inputs[fit_id] = (bundle,tuple(selected))
                        reconstruction_id = fingerprint(self.identity,*fit_id)[:24]
                        self.tables['diagnostics'].extend(dict(reconstruction_id=reconstruction_id,**context,**{
                          k:v for k,v in item.items() if k not in context}) for item in result.diagnostics)
                        for i,j in zip(*np.where(~bundle.observed & bundle.eligible(self.settings['allow_unknown']))):
                            self.tables['imputed'].append(dict(reconstruction_id=reconstruction_id,
                                patient_id=bundle.values.index[i],feature=bundle.values.columns[j],
                                imputed=bool(result.imputed_mask.iat[i,j]), provenance=result.provenance.iat[i,j]))
                    result = cache[fit_id]
                    context['reconstruction_id'] = fingerprint(self.identity,*fit_id)[:24]
                    context['n_imputed'] = int(result.imputed_mask.to_numpy().sum())
                    return self.native_space(rep,bundle,result,selected), {}

                prior = historical.get(rep)
                row, item = self.attempt('values',context,build,reference=prior['mapped'] if prior else None)
                if ready is not None:
                    row['seconds'] += ready[1]
                    row['warnings'] = '|'.join(sorted(set(ready[2]) |
                                              set(filter(None,row.get('warnings','').split('|')))))
                self.tables['representations'].append(row)
                if item:
                    self.results[rep,method,panel,draw] = (row,*item,bundle,cache[fit_id])
                    if prior:
                        self.compare_geometry(row['experiment_id'],item[0],prior['space'],f'{rep}/HISTORICAL_REFERENCE')
        for rep in REPRESENTATIONS:
            prior = historical.get(rep)
            row = self.record(kind='historical_reference', status='PASS' if prior else 'NOT_ESTIMABLE',
                        reason='' if prior else 'HISTORICAL_REPRESENTATION_UNAVAILABLE', representation=rep,
                        method='HISTORICAL_REFERENCE', n_processed=len(self.ids) if prior else 0)
            self.tables['representations'].append(row)
        for panel, method in product(('NATIVE','COMMON'),METHODS):
            for a,b in combinations(REPRESENTATIONS,2):
                lhs,rhs = self.results.get((a,method,panel,0)),self.results.get((b,method,panel,0))
                if lhs and rhs:
                    comparison = concordance(lhs[2],rhs[2])
                    self.tables['representations'].append(dict(kind='cross_representation',representation=a,
                        target_representation=b, panel=panel,method=method, **comparison))
                    self.compare_geometry(lhs[0]['experiment_id'],lhs[1],rhs[1],rhs[0]['experiment_id'])

    def _profile(self, bundle, mask, sampled_ids=None):
        temporal = self.temporal
        if temporal is not None:
            selected = [c for c in temporal.values if c.rsplit('/',1)[0] in bundle.values]
            ids = bundle.values.index if sampled_ids is None else sampled_ids
            temporal = ObservationProfile(
                temporal.values.loc[ids,selected].set_axis(bundle.values.index),
                temporal.denominators.loc[ids,selected].set_axis(bundle.values.index),temporal.evidence)
        return mask_profile(bundle,mask,temporal)

    def observation(self):
        prior = self.historical.get('R0',{}).get('mapped')
        profiles, fused = {}, {}
        self.fusion = []
        for rep,mask in product(REPRESENTATIONS,MASKS):
            bundle = self.raw[rep]
            feature_id = self.feature_id(bundle)
            identity = dict(representation=rep,method='MASK',mask=mask,panel='NATIVE',feature_set_id=feature_id)
            # Equal full-data feature sets can diverge after patient resampling.
            key = (rep if mask in {'B1','B2','B3'} else feature_id,mask)
            if key in profiles:
                existing = profiles[key][0]
                self.tables['masks'].append(self.record(kind='mask_only_link',status=existing['status'],
                    reason=existing['reason'],linked_experiment_id=existing['experiment_id'],weight=1.,**identity))
                continue
            profile, matrix = None, None

            def control_build():
                nonlocal profile,matrix
                profile = self._profile(bundle,mask)
                matrix,support = mask_distance(profile)
                identity['evidence'] = profile.evidence
                identity['finite_pair_fraction'] = float(np.isfinite(matrix[np.triu_indices(len(matrix),1)]).mean())
                for a,b in zip(*np.triu_indices(len(matrix),1)):
                    self.tables['mask_support'].append(dict(feature_set_id=feature_id,mask=mask,
                       patient_a=self.ids[a],patient_b=self.ids[b],shared_weight=support[a,b],
                       evaluable=bool(np.isfinite(matrix[a,b]))))
                for group in profile.denominators:
                    self.tables['mask_denominators'].extend(dict(feature_set_id=feature_id,mask=mask,group=group,
                        patient_id=patient,n_opportunities=value,evidence=profile.evidence)
                        for patient,value in profile.denominators[group].items())
                distance,scales = fuse_distance(None,matrix,1.)
                empty = pd.DataFrame(index=bundle.values.index)
                space,geometry = distance_space(empty,distance,'MASK_ONLY')
                return space,{**scales,**geometry}

            row, item = self.attempt('mask_only',{**identity,'weight':1.},control_build,reference=prior)
            # Build-time fields are tracked even when the topology is unestimable.
            row.update({k:v for k,v in identity.items() if k in {'evidence','finite_pair_fraction'}})
            self.tables['masks'].append(row)
            self.tables['controls'].append(row)
            profiles[key] = (row,profile,matrix,item[1] if item else None)
            if item and mask in {'B1','B2','B3'}:
                self.fusion.append(({**row,'method':'MASK'},item[1]))
            if mask=='B1' and profile is not None:
                jac,support = mask_distance(profile,jaccard=True)
                def jaccard_build():
                    d,scale = fuse_distance(None,jac,1.)
                    space,geo = distance_space(pd.DataFrame(index=bundle.values.index),d,'MASK_ONLY_JACCARD')
                    return space,{**scale,**geo}
                row,_ = self.attempt('mask_only_jaccard',{**identity,'weight':1.},jaccard_build,reference=prior)
                self.tables['masks'].append(row)
                self.tables['controls'].append(row)
        for rep,method,mask in product(REPRESENTATIONS,METHODS,MASKS):
            if rep=='R3' and method=='I5':
                continue
            weights = fusion_weights(method,mask,self.settings)
            for draw in range(self.settings['draws'] if method in STOCHASTIC_METHODS else 1):
                native = self.results.get((rep,method,'NATIVE',draw))
                fid = self.feature_id(self.raw[rep])
                control,profile,matrix,control_mapped = profiles[rep if mask in {'B1','B2','B3'} else fid,mask]
                base = dict(representation=rep,method=method,draw=draw,mask=mask,panel='NATIVE',
                            feature_set_id=self.feature_id(self.completed[rep]),mask_feature_set_id=fid)
                for weight in sorted(set(self.settings['lambda_grid'])-set(weights)):
                    self.tables['masks'].append(self.record(kind='fusion',status='SKIPPED_BY_GATE',
                        reason='OUTSIDE_PRESPECIFIED_MASK_WEIGHT_GRID',**base,weight=weight))
                for weight in weights:
                    context = {**base,'weight':weight}
                    if weight==1:
                        row = self.record(kind='fusion_link',status=control['status'],reason=control['reason'],
                                          linked_experiment_id=control['experiment_id'],**context)
                        row.update({k:control[k] for k in ('coverage_eligible','n_covered','n_assigned','n_processed') if k in control})
                        reference = fused.get((rep,method,draw,0.))
                        if control_mapped is not None and reference:
                            row.update(concordance(reference,control_mapped))
                        self.tables['masks'].append(row)
                        continue
                    if weight==0 and mask!='B1':
                        link = fused.get((rep,method,draw,'row'))
                        if link:
                            self.tables['masks'].append(self.record(kind='fusion_link',status=link['status'],
                                reason=link['reason'],linked_experiment_id=link['experiment_id'],**context))
                        continue
                    if native is None or (weight>0 and matrix is None):
                        self.tables['masks'].append(self.record(kind='fusion',status='SKIPPED_BY_GATE',
                            reason='VALUES_OR_OBSERVATION_NOT_ESTIMABLE',**context))
                        continue
                    def build():
                        distance,scales = fuse_distance(native[1].distance,matrix,weight)
                        space,geometry = distance_space(native[1].raw,distance,'DISTANCE_FUSION')
                        return space,{**scales,**geometry}
                    reference = fused.get((rep,method,draw,0.))
                    row,item = self.attempt('fusion',context,build,reference=reference if weight>0 else native[2])
                    self.tables['masks'].append(row)
                    if weight==0:
                        fused[rep,method,draw,'row'] = row
                        if item:
                            fused[rep,method,draw,0.] = item[1]
                            self.compare_geometry(row['experiment_id'],item[0],native[1],native[0]['experiment_id'])
                    if item and draw==0 and ((method=='I0' and mask in {'B1','B2','B3'})
                            or (method=='I1' and mask in {'B1','B3'} and weight in self.settings['priority_weights'])):
                        self.fusion.append((row,item[1]))
        self.observed_sensitivity()

    def observed_sensitivity(self):
        from .s02_representations import metric_mds
        for rep in REPRESENTATIONS:
            raw = self.raw[rep]
            for threshold in [self.settings['min_shared_weight'],*self.settings['observed_weight_sensitivity']]:
                context = dict(representation=rep, panel='NATIVE', weight=threshold,feature_set_id=self.feature_id(raw),
                               method='OBSERVED_GOWER' if rep=='R3' else 'OBSERVED_DISTANCE_EQUAL_FAMILY')
                def build():
                    weights = dict.fromkeys(raw.values.columns,1.) if rep=='R3' else None
                    matrix,shared,total,domains = observed_distance(raw,self.settings,weights=weights,min_weight=threshold)
                    idx = np.triu_indices(len(matrix),1)
                    context['finite_pair_fraction'] = float(np.isfinite(matrix[idx]).mean())
                    eid = fingerprint(self.identity,self.cohort,'observed_distance',
                        {k:context[k] for k in ('representation','method','panel','weight')},context['feature_set_id'])[:24]
                    for a,b in zip(*idx):
                        self.tables['mask_support'].append(dict(experiment_id=eid,feature_set_id=context['feature_set_id'],
                            mask='OBSERVED_DISTANCE',patient_a=self.ids[a],patient_b=self.ids[b],
                            shared_weight=shared[a,b],total_eligible_weight=total[a,b],
                            shared_domains=domains[a,b],evaluable=bool(np.isfinite(matrix[a,b]))))
                    if rep=='R3':
                        from .s02_representations import Space
                        validate_distance(matrix)
                        norm = np.linalg.norm(matrix)
                        if norm==0:
                            raise NotEstimable('DEGENERATE_DISTANCE')
                        lens = metric_mds(matrix,self.seed)
                        d2 = np.linalg.norm(lens[:,None,:]-lens[None,:,:],axis=2)
                        return Space(raw.values,lens,matrix,matrix,pd.DataFrame(),'OBSERVED_GOWER_MDS',list(raw.values)), {
                            'relative_lens_stress':float(np.linalg.norm(d2-matrix)/norm)}
                    return distance_space(raw.values,matrix,'OBSERVED_DISTANCE_PCOA')
                previous = self.historical.get(rep)
                row,item = self.attempt('observed_distance',context,build,reference=previous['mapped'] if previous else None)
                self.tables['masks'].append(row)
                if item and previous:
                    self.compare_geometry(row['experiment_id'],item[0],previous['space'],f'{rep}/HISTORICAL_REFERENCE')

    def refit_worker(self):
        """Keep only the inputs needed by refits, not accumulated result tables."""
        worker = object.__new__(type(self))
        fields = ('settings','seed','protocol','identity','cohort','values','baseline','registry','manifest','family','config',
                  'lab_frame','lab_groups','feature_to_lab','ids','evidence','temporal')
        for name in fields:
            setattr(worker, name, getattr(self, name))
        worker.preparation = copy(self.preparation)
        if worker.preparation is not None:
            # Only training_catalogue is used, not the longitudinal master.
            worker.preparation.master = None
        return worker

    def refit_for_draw(self, positions, repetition_seed=None):
        """Prepare once per ordered sample, keeping multiplicities in the fit.

        The returned closure lives only within one task. Native/common fits
        may share work only for identical typed bundles and selected encodings.
        Fusion geometries and Mapper outputs are always scenario-specific.
        """
        ids = self.ids[positions]
        seed = child_seed(self.seed,tuple(positions.tolist())) if repetition_seed is None else repetition_seed
        prepared = None
        spaces = {}
        masks = {}

        def fit(row):
            nonlocal prepared
            rep,method,panel = row['representation'],row['method'],row['panel']
            if prepared is None:
                prepared = self.prepare(ids)
            panels,raw,completed = prepared
            try:
                def observation_matrix():
                    key = (rep,row['mask'])
                    if key not in masks:
                        masks[key] = mask_distance(self._profile(raw[rep],row['mask'],ids))[0]
                    return masks[key]
                if row['kind']=='mask_only':
                    distance,_ = fuse_distance(None,observation_matrix(),1.)
                    return distance_space(pd.DataFrame(index=raw[rep].values.index),
                                          distance,'MASK_ONLY')[0]
                bundle = self.bundle_for(completed,rep,panel)
                selected = self.selected(bundle,panels[rep])
                key = (rep,method,tuple(selected))
                entries = spaces.setdefault(key,[])
                entry = next(((value,error) for previous,value,error in entries
                              if equivalent_bundles(previous,bundle)),None)
                if entry is None:
                    try:
                        result = self.fit(bundle,method,0,seed,rep,selected,groups=ids)
                        space = self.native_space(rep,bundle,result,selected)
                    except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError,subprocess.SubprocessError) as exc:
                        entries.append((bundle,None,exc))
                        raise
                    entries.append((bundle,space,None))
                else:
                    space,error = entry
                    if error is not None:
                        raise error
                if row['kind']=='fusion':
                    distance,_ = fuse_distance(space.distance,observation_matrix(),row['weight'])
                    return distance_space(space.raw,distance,'DISTANCE_FUSION')[0]
                return space
            except (NotEstimable,legacy.MappingError,legacy.BlockNotEstimable) as exc:
                raise ResampleNotEstimable(str(exc)) from exc
        return fit

    def _refit(self, positions, row, repetition_seed):
        # Single-scenario reference path; preserve explicit seed callers.
        return self.refit_for_draw(positions,repetition_seed)(row)

    def sampling(self):
        successes = [(r,m) for (rep,method,panel,draw),(r,_,m,_,_) in self.results.items()
                     if draw==0]
        successes.extend(getattr(self,'fusion',[]))
        covered_stability = {}
        worker = self.refit_worker()
        cache = self.protocol.cache / 'resampling' if self.protocol.cache is not None else None
        settings = {**self.settings, **(self.topology.settings if self.topology else {}),
                    'workers':self.protocol.workers}
        groups = {}
        for row,mapped in successes:
            if self.protocol.profile=='screen' and row['method'] not in {'I0','I1','I2','I5','MASK'}:
                self.record(kind='sampling',status='SCREEN_ONLY',reason='REFITS_RESERVED_FOR_FULL',
                            representation=row['representation'],method=row['method'],panel=row['panel'])
                continue
            eid = row['experiment_id']
            scene = self.topology.scenarios[eid] if self.topology else None
            budget,boots,comparison_group = comparison_budget(row,settings)
            if scene is not None:
                scene['meta'].update(resampling_comparison_group=comparison_group,
                                     planned_subsampling_replicates=budget,
                                     planned_bootstrap_replicates=boots)
            row['resampling_comparison_group'] = comparison_group
            # Bound parent/worker memory to one representation at a time.
            groups.setdefault(row['representation'],[]).append((row,mapped,scene,budget,boots))

        config = self.config
        for representation,group in groups.items():
            for mode in ('classic_bootstrap','repeated_subsampling'):
                plans = []
                for row,_,scene,budget,boots in group:
                    plans.append(dict(row={k:row[k] for k in ('experiment_id','kind','representation',
                                      'method','panel','mask','weight') if k in row},
                                      ids=np.asarray(scene['ids'],dtype=str) if scene is not None else None,
                                      requested=boots if mode=='classic_bootstrap' else budget))
                print(f'Graph02 refits {representation}/{mode}: {len(plans)} scenarios, '
                      f'{max(p["requested"] for p in plans)} draws, workers={self.protocol.workers}',flush=True)
                started = monotonic()
                candidates = grouped_candidates(plans,len(self.ids),worker.refit_for_draw,
                    lambda space: analyze(space,config),settings,seed=self.seed,method=mode,
                    cache_dir=cache,cache_key=self.identity,workers=self.protocol.workers)
                for row,mapped,scene,budget,boots in group:
                    eid = row['experiment_id']
                    requested = boots if mode=='classic_bootstrap' else budget
                    result = resample(mapped['community_sets'],len(self.ids),None,None,settings,
                        seed=self.seed,identifier=eid,method=mode,replicates=requested,
                        topology=scene,computed=candidates.pop(eid))
                    for attempt in result['attempts']:
                        self.record(kind='sampling_replicate',resampling_method=mode,
                            status={'success':'PASS','failed':'FAILED','NOT_ESTIMABLE':'NOT_ESTIMABLE'}[attempt['status']],
                            reason=attempt['reason'],control=eid,replicate=attempt['replicate_id'],
                            seed=attempt['seed'],n_processed=attempt['n_unique_patients'],
                            sample_sha256=attempt['sample_sha256'],
                            resampling_comparison_group=row['resampling_comparison_group'])
                    # Preserve historical community outputs: subsampling only.
                    if mode=='classic_bootstrap':
                        continue
                    for stability in result['stability']:
                        row_out = {**stability,'experiment_id':eid,'availability':stability['n_evaluable']/stability['n_requested'],
                                   'match_jaccard':self.settings['match_jaccard'],'stable_threshold':self.settings['stable_threshold']}
                        row_out['stable'] &= row_out['availability']>=self.settings['min_availability']
                        row_out['stable'] &= bool(mapped['supported'][row_out['community_id']])
                        if row_out['stable']:
                            hard,_,_ = valid_membership(mapped)
                            covered_stability.setdefault(eid,set()).update(self.ids[hard==row_out['community_id']])
                        self.tables['stability'].append(row_out)
                    row['resampling_success_fraction'] = result['n_success']/result['n_requested']
                print(f'Graph02 refits {representation}/{mode} elapsed_s={monotonic()-started:.2f}',flush=True)
        for coverage in self.tables['coverage']:
            coverage['stable'] = coverage['patient_id'] in covered_stability.get(coverage['experiment_id'],())

    def perturbations(self, old_controls, old_ablations):
        self.tables['controls'].extend({**r,'method':'HISTORICAL_CONTROL'} for r in old_controls)
        self.tables['ablations'].extend({**r,'method':'HISTORICAL_ABLATION'} for r in old_ablations)
        for rep in REPRESENTATIONS:
            item = self.results.get((rep,'I0','NATIVE',0))
            if item is None:
                continue
            row,space,mapped,bundle,_ = item
            grid = self.config['mapper']
            existing = self.grid
            grid_values = list(product(existing['n_cubes'],existing['perc_overlap']))
            if self.protocol.profile=='smoke':
                grid_values = grid_values[:1]
            elif self.protocol.profile=='screen':
                grid_values = grid_values[::max(1,len(grid_values)//3)][:3]
            for cubes, overlap in grid_values:
                setting = {**self.config,'mapper':{**grid,'n_cubes':cubes,'perc_overlap':overlap}}
                context = dict(representation=rep,method='I0',panel='NATIVE',parameter=f'{cubes}/{overlap}',
                               feature_set_id=row['feature_set_id'])
                variant,_ = self.attempt('parameter',context,lambda:(space,{}),reference=mapped,setting=setting)
                self.tables['representations'].append(variant)
        primary = self.results.get(('R0','I0','NATIVE',0))
        if not primary:
            return
        row,_,mapped,bundle,treatment = primary
        selected = self.selected(bundle,self.panels['R0'])
        worker = self.refit_worker()
        def permutation(repetition):
            seed = child_seed(worker.seed,'permutation',repetition)
            rng = np.random.default_rng(seed)
            from dataclasses import replace
            permuted = bundle.values.copy()
            for feature in permuted:
                observed = bundle.observed[feature]
                permuted.loc[observed,feature] = rng.permutation(permuted.loc[observed,feature].to_numpy())
            permuted = replace(bundle,values=permuted)
            def build():
                result = worker.fit(permuted,'I0',0,seed,'R0',selected)
                return worker.native_space('R0',permuted,result,selected), {}
            return repetition,seed,evaluate_attempt(build,worker.config,False)
        for repetition,seed,evaluated in ordered_map(permutation,range(self.settings['permutations']),
                                                     self.protocol.workers,bounded=True):
            out,_ = self.attempt('permutation',dict(representation='R0',method='I0',panel='NATIVE',
                control='PERMUTED_OBSERVED_VALUES',replicate=repetition,seed=seed),None,
                reference=mapped,store=False,evaluated=evaluated)
            self.tables['controls'].append(out)
        for label, features in [
                                ('SEROLOGY',[f for f in selected if self.family[f]=='SERO'])]:
            context = dict(representation='R0',method='I0',panel='NATIVE',ablation=label)
            if not features:
                out = self.record(kind='ablation',status='NOT_ESTIMABLE',reason='NO_TARGET_FEATURES_SELECTED',**context)
            else:
                remaining = [f for f in selected if f not in features]
                reduced = bundle.slice(columns=self.sources_for(bundle,remaining))
                context['feature_set_id'] = self.feature_id(reduced)
                def build_ablation():
                    completed = self.fit(reduced,'I0',0,child_seed(self.seed,'ablation',label),'R0',remaining)
                    return self.native_space('R0',reduced,completed,remaining),{}
                out,_ = self.attempt('ablation',context,build_ablation,reference=mapped)
                out['removed_features'] = '|'.join(features)
            self.tables['ablations'].append(out)
        # Prespecified non-identifiable MNAR offsets on originally missing continuous cells.
        from .s02_reconstruction import scales
        for delta in [-.5,-.25,.25,.5]:
            modified = treatment.values.copy()
            for feature in bundle.metadata.index[bundle.metadata.kind.eq('continuous')]:
                target = treatment.imputed_mask[feature]
                scale = scales(bundle.values[feature].dropna())
                if scale>0:
                    modified.loc[target,feature] += delta*scale
            def delta_build():
                from dataclasses import replace
                return self.native_space('R0',bundle,replace(treatment,values=modified),selected), {}
            out,_ = self.attempt('delta',dict(representation='R0',method='I0',panel='NATIVE',
                 parameter=delta),delta_build,reference=mapped)
            self.tables['representations'].append(out)

    def consensus(self):
        panels = {}
        for (representation,method,panel,draw),(_,_,mapped,_,_) in self.results.items():
            panels.setdefault(panel,{}).setdefault(representation,{}).setdefault(method,[]).append(mapped)
        summaries = []
        for rep,methods in panels.get('NATIVE',{}).items():
            for method, draws in methods.items():
                if len(draws)>1:
                    level = f'INTRA_IMPUTATION/{rep}/{method}'
                    summaries.append((level,{rep:{method:draws}},1))
                    self._imputation_stability(rep, draws, method=method)
            summaries.append((f'INTRA_REPRESENTATION/{rep}',{rep:methods},1))
        if panels.get('COMMON'):
            summaries.append(('INTER_REPRESENTATION/COMMON',panels['COMMON'],self.settings['min_representations']))
        for level,items,min_representations in summaries:
            summary = co_membership(items,len(self.ids))
            groups = robust_cores(summary,self.settings,min_representations=min_representations)
            cores = {i:(c,core) for c,core in enumerate(groups) for i in core}
            for i,j in zip(*np.triu_indices(len(self.ids))):
                key = dict(level=level,patient_a=self.ids[i],patient_b=self.ids[j])
                self.tables['consensus'].append(dict(**key,co_membership_hard=summary['hard'][i,j],
                    co_membership_soft=summary['soft'][i,j],hard_numerator=summary['hard_n'][i,j],
                    soft_numerator=summary['soft_n'][i,j]))
                self.tables['support'].append(dict(**key,draw_count=summary['draw_count'][i,j],
                    method_count=summary['method_count'][i,j],representation_count=summary['representation_count'][i,j],
                    hard_weight=summary['hard_w'][i,j],soft_weight=summary['soft_w'][i,j],
                    status='PASS' if summary['hard_w'][i,j]>0 else 'NOT_EVALUABLE'))
            entropy,coverage = np.zeros(len(self.ids)),np.zeros(len(self.ids))
            entropy_weight = np.zeros(len(self.ids))
            for methods in items.values():
                for draws in methods.values():
                    weight = 1/(len(items)*len(methods)*len(draws))
                    for mapped in draws:
                        _,p,valid = valid_membership(mapped)
                        coverage += weight*mapped['covered']
                        if mapped['supported'].sum()>1:
                            with np.errstate(divide='ignore',invalid='ignore'):
                                entropy += weight*(-np.where(p>0,p*np.log(p),0).sum(axis=1)/np.log(mapped['supported'].sum()))
                            entropy_weight += weight*valid
            for i,patient in enumerate(self.ids):
                core, members = cores.get(i,(None,[]))
                others = [j for j in members if j!=i]
                dispersion = float(np.std(summary['hard'][i,others])) if others else np.nan
                self.tables['uncertainty'].append(dict(level=level,patient_id=patient, core_id=core,
                    coverage_weight=float(coverage[i]),assignment_weight=float(summary['hard_w'][i,i]),
                    entropy=entropy[i]/entropy_weight[i] if entropy_weight[i]>0 else np.nan,
                    core_dispersion=dispersion,status='CORE' if members else 'UNASSIGNED',
                    reason='' if members else 'PAIR_SUPPORT_OR_CORE_THRESHOLD_NOT_MET'))

    def _imputation_stability(self, rep, draws, *, method):
        anchor = draws[0]
        hits = np.zeros(len(anchor['community_sets']),dtype=int)
        eligible = np.zeros_like(hits)
        for other in draws[1:]:
            a = anchor['community_sets']
            b = [group for i,group in enumerate(other['community_sets']) if other['supported'][i]]
            idx = [i for i,s in enumerate(a) if len(s)>=self.settings['minimum_match_patients'] and anchor['supported'][i]]
            eligible[idx] += 1
            matched,_ = match_sets([a[i] for i in idx],b)
            for row in matched:
                hits[idx[row['reference']]] += row['jaccard']>=self.settings['match_jaccard']
        for c,n in enumerate(eligible):
            total = len(draws)-1
            fraction = hits[c]/n if n else np.nan
            self.tables['stability'].append(dict(representation_id=rep,community_id=c,method='IMPUTATION_DRAWS',imputation_method=method,
                n_requested=total,n_success=total,n_evaluable=n,matched_successes=hits[c],stability=fraction,
                availability=n/total,stable=n/total>=self.settings['min_availability'] and fraction>=self.settings['stable_threshold']))

    def write(self, directory, figures=None, figure_prefix=None):
        for name, artifact in TABLES.items():
            rows = self.tables[name]
            if name=='features':
                columns = ['source_column','source','coverage_pre','coverage_post','threshold','lineage',
                           'n_nonmissing_baseline','n_unique_baseline','unit_review_status','retained_feature',
                           'derivation_group','lab_group','expected_lab_concept','exclusion_reason','valid_lower','valid_upper']
                details = self.manifest.drop_duplicates('source_column').reindex(columns=columns)
                rows = pd.DataFrame(rows).merge(details, left_on='feature',right_on='source_column',how='left')
            save_table(directory/artifact,rows)
        for name, artifact in PARQUETS.items():
            rows = self.tables[name]
            if not rows:
                rows = pd.DataFrame(columns={'observed':['patient_id','feature','observed','applicability','collection_opportunity','missing_reason'],
                    'imputed':['reconstruction_id','patient_id','feature','imputed','provenance'],'hidden':['fold','scenario','patient_id','feature'],
                    'membership':['experiment_id','patient_id','community_id','probability','hard'],
                    'consensus':['level','patient_a','patient_b','co_membership_hard','co_membership_soft'],
                    'support':['level','patient_a','patient_b','hard_weight','soft_weight'],
                    'mask_support':['mask','patient_a','patient_b','shared_weight','evaluable'],
                    'mask_denominators':['mask','patient_id','group','n_opportunities'],
                    'nodes':['experiment_id','node_id','patient_id'],'edges':['experiment_id','source_node','target_node'],
                    'lens':['experiment_id','patient_id','lens_1','lens_2']}[name])
            pd.DataFrame(rows).to_parquet(directory/artifact,index=False)
        files = {artifact:directory/artifact for artifact in [*TABLES.values(),*PARQUETS.values()]}
        # Data and presentation artifacts are published in different roots.
        # Keep both inventories relative to their own root, never using "..".
        figure_hashes = {path.name: digest(path) for path in self.figures(figures)} if figures is not None else {}
        attempts = pd.DataFrame(self.tables['attempts'])
        execution_complete = self.protocol.stage=='release' and not attempts.status.isin(['FAILED','PLANNED']).any()
        scientific = 'CLINICAL_RUN_NOT_EXECUTED' if self.protocol.synthetic else 'EXPLORATORY'
        required_base = attempts.loc[(attempts.kind=='values') & attempts.panel.eq('NATIVE')] if 'panel' in attempts else attempts.iloc[0:0]
        unresolved_key_methods = (required_base.method.isin(['I0','I1','I5','I6']) &
                                  required_base.status.isin(['NOT_ESTIMABLE','FAILED','SKIPPED_BY_GATE'])).any() if 'method' in required_base else True
        status = ('FULL' if self.protocol.profile=='full' and execution_complete and not self.protocol.synthetic
                  and not unresolved_key_methods and 'R0' in getattr(self,'historical',{}) else 'PARTIAL_OR_EXPLORATORY')
        report = dict(schema_version='graph02.reconstruction.v2',run_id=self.identity,git_commit=self.commit,
            code_sha256=self.code_sha,config_sha256=self.protocol.sha256,seed=self.seed,profile=self.protocol.profile,
            stage=self.protocol.stage,source_input_sha256=self.source_hashes,source_input_hash=self.source_hashes['integrated'],
            cohort_id=self.cohort,feature_set_id=self.feature_id(self.completed['COMMON']),
            n_patients=len(self.ids),n_features=self.raw['ALL'].values.shape[1],
            reference_config_id='R0/I0/NATIVE',
            reference_status='PASS' if 'R0' in getattr(self,'historical',{}) else 'NOT_ESTIMABLE',
            valid_alternative_config_ids=sorted(r[0]['experiment_id'] for r in self.results.values()),
            planned_subsamples_per_primary=self.settings['subsamples'],
            planned_imputations=self.settings['draws'],
            graph03_compatibility_version='graph02_current_v1',graph03_defining=False,
            pipeline_complete=bool(execution_complete),scientific_status=scientific,release_status=status,
            artifact_status_counts={str(k):int(v) for k,v in attempts.status.value_counts().items()},
            dependencies=dependency_versions(),
            execution_resources={'workers':self.protocol.workers,'threads_per_parallel_worker':1},
            sha256_by_artifact={name:digest(path) for name,path in files.items()},
            sha256_by_figure=figure_hashes,
            required_for_full=['validated hierarchical MFA completion','published clinical review gates'],
            clinical_metadata_assumptions=dict(unknown_applicability_eligible=self.settings['allow_unknown'],
                observation='effective_available_after_Graph01_baseline_QC',
                observation_evidence='available' if self.evidence is not None and not self.evidence.empty else 'unavailable',
                temporal_evidence='available' if self.temporal is not None else 'unavailable'))
        write_json(directory/MANIFEST,report)
        return report

    def figures(self, folder):
        from matplotlib import pyplot as plt
        generated = []
        watermark = 'Synthetic fixture' if self.protocol.synthetic else 'Exploratory reconstruction'

        def finish(fig, name, description):
            name = '02_graph_reconstruction_' + name
            fig.suptitle(f'{watermark} | {description}',fontsize=12)
            fig.text(.5,.015,f'{len(self.ids)} baseline patients · {self.protocol.profile} profile',
                     ha='center',fontsize=9,color='#42566b')
            save_figure(fig,folder,name)
            generated.extend(folder/f'{name}.{suffix}' for suffix in ('png','pdf'))

        # Plot aggregate counts outside synthetic mode; patient-level figures
        # remain in the authorized release and are never marked shareable.
        raw = self.raw['ALL']
        state = [(raw.observed, 'Observed'), (raw.applicability.eq('NOT_APPLICABLE'), 'Not applicable'),
                 (raw.applicability.eq('UNKNOWN') & ~raw.observed, 'Unknown applicability')]
        groups = list(raw.metadata.groupby('family').groups.items())
        if groups:
            fig,ax = plt.subplots(figsize=(8,4))
            for k,(mask,label) in enumerate(state):
                matrix = np.array([mask.loc[:,cols].to_numpy().mean() for _,cols in groups])
                ax.bar(np.arange(len(groups))+(k-1)*.25,matrix,width=.25,label=label)
            ax.set_xticks(np.arange(len(groups)),[name for name,_ in groups])
            ax.set(ylabel='Fraction of baseline cells',ylim=(0,1))
            ax.legend(loc='upper right')
            finish(fig,'missingness','Observation and applicability by family')
            combined = np.column_stack([np.where(raw.observed[cols].any(axis=1),2,
                         np.where(raw.applicability[cols].eq('NOT_APPLICABLE').all(axis=1),0,
                         np.where(raw.applicability[cols].eq('UNKNOWN').any(axis=1),1,3))) for _,cols in groups])
            from matplotlib.colors import ListedColormap
            fig,ax = plt.subplots(figsize=(7,5))
            image = ax.imshow(combined,aspect='auto',interpolation='none',
                             cmap=ListedColormap(['#576274','#e3be78','#318a87','#c7d5e3']),vmin=-.5,vmax=3.5)
            ax.set_xticks(np.arange(len(groups)),[name for name,_ in groups])
            ax.set(ylabel='Baseline rows in release order')
            ax.set_yticks([])
            cbar = fig.colorbar(image,ax=ax,ticks=range(4))
            cbar.ax.set_yticklabels(['Not applicable','Unknown','Any observed','Applicable, missing'])
            finish(fig,'observation_heatmap','Baseline availability by feature family')

        scores = pd.DataFrame(self.tables['benchmark'])
        if not scores.empty:
            select = scores.loc[scores.feature.notna() & scores.n_evaluable.gt(0)]
            if not select.empty:
                by = select.groupby(['method','type'])[['n_imputed','n_evaluable']].sum()
                ratio = (by.n_imputed/by.n_evaluable).unstack()
                fig,axes = plt.subplots(1,2,figsize=(11,4))
                ratio.plot.bar(ax=axes[0],legend=True)
                axes[0].set(ylabel='Hidden cells reconstructed',ylim=(0,1))
                if 'normalized_mae' in select:
                    medians = select.loc[select.type.eq('continuous')].groupby(['method','scenario']).normalized_mae.median()
                    if medians.notna().any():
                        medians.unstack().plot.bar(ax=axes[1],legend=True)
                axes[1].set(ylabel='Median normalized MAE')
                finish(fig,'benchmark','Held-out reconstruction by type and scenario')
        combinations = pd.DataFrame(self.tables['representations'])
        if not combinations.empty:
            native = combinations.loc[combinations.kind.eq('values') & combinations.panel.eq('NATIVE')]
            if 'coverage_eligible' in native and native.coverage_eligible.notna().any():
                fig,axes = plt.subplots(1,3,figsize=(13,4))
                for ax,field,label in zip(axes,['coverage_eligible','n_communities','resampling_success_fraction'],
                                          ['Eligible coverage','Communities','Successful refits']):
                    if field in native and native[field].notna().any():
                        native.groupby(['representation','method'])[field].mean().unstack().plot.bar(ax=ax,legend=False)
                    ax.set(ylabel=label)
                axes[0].legend(fontsize=7)
                finish(fig,'representations','Native representation results by imputation method')
            for metric in ('ari','nmi'):
                if metric not in combinations:
                    continue
                subset = combinations.loc[combinations.kind.eq('cross_representation') & combinations.panel.eq('COMMON')
                                          & combinations.method.eq('I0')]
                if not subset.empty:
                    arr = np.full((5,5),np.nan)
                    denom = np.zeros((5,5),int)
                    for row in subset.itertuples():
                        a,b = (REPRESENTATIONS.index(v) for v in (row.representation,row.target_representation))
                        arr[a,b] = arr[b,a] = getattr(row,metric)
                        denom[a,b] = denom[b,a] = row.n_common
                    fig,ax = plt.subplots(figsize=(6,5))
                    image = ax.imshow(arr,cmap='viridis',vmin=0 if metric=='nmi' else -1,vmax=1)
                    ax.set_xticks(range(5),REPRESENTATIONS)
                    ax.set_yticks(range(5),REPRESENTATIONS)
                    for i,j in zip(*np.where(denom>0)):
                        ax.text(j,i,f'n={denom[i,j]}',ha='center',va='center',fontsize=8,
                                color='white' if np.isfinite(arr[i,j]) and arr[i,j]<.6 else 'black')
                    fig.colorbar(image,ax=ax)
                    finish(fig,'common_'+metric,f'I0 common features: {metric.upper()} and common assignment')
        masks = pd.DataFrame(self.tables['masks'])
        if not masks.empty and 'coverage_eligible' in masks:
            curve = masks.loc[masks.kind.isin(['fusion','fusion_link']) & masks.representation.eq('R0') & masks['mask'].eq('B1')]
            if not curve.empty and curve.coverage_eligible.notna().any():
                fig,axes = plt.subplots(1,2,figsize=(10,4))
                for method,g in curve.groupby('method'):
                    m = g.groupby('weight').mean(numeric_only=True)
                    axes[0].plot(m.index,m.coverage_eligible,'o-',label=method)
                    if 'ari' in m:
                        axes[1].plot(m.index,m.ari,'o-',label=method)
                axes[0].set(xlabel='Mask weight',ylabel='Eligible coverage',ylim=(0,1))
                axes[1].set(xlabel='Mask weight',ylabel='ARI vs zero weight',ylim=(-1,1))
                axes[0].legend(fontsize=8)
                finish(fig,'fusion','R0 B1 distance fusion from clinical to mask geometry')
        geometry = pd.DataFrame(self.tables['geometry'])
        if not geometry.empty:
            good = geometry.loc[geometry.metric.isin(['distance_spearman','knn_overlap','relative_lens_stress'])]
            if not good.empty:
                fig,ax = plt.subplots(figsize=(7,4))
                metrics = [g.value.dropna() for _,g in good.groupby('metric')]
                ax.boxplot(metrics)
                ax.set_xticks(np.arange(1,len(metrics)+1),[key.replace('_',' ') for key,_ in good.groupby('metric')])
                ax.tick_params(axis='x',labelrotation=12)
                finish(fig,'geometry','Distances, neighborhood overlap and lens stress')
        if 'R0' in getattr(self,'historical',{}):
            primary = self.historical['R0']
            comparison = self.results.get(('R0','I0','NATIVE',0))
            items = [('Historical R0',primary['space'],primary['mapped'])]
            if comparison:
                items.append(('R0 I0',comparison[1],comparison[2]))
            fig,axes = plt.subplots(1,len(items),figsize=(5*len(items),4),squeeze=False)
            for ax,(label,space,mapped) in zip(axes[0],items):
                ax.scatter(*space.lens.T,s=10,color='#a6b5c3',alpha=.55)
                positions = {node:space.lens[sorted(members)].mean(axis=0) for node,members in mapped['nodes'].items()}
                for a,b in mapped['nerve'].edges():
                    ax.plot(*np.stack([positions[a],positions[b]]).T,color='#617587',linewidth=.75)
                for node, xy in positions.items():
                    ax.scatter(*xy,s=14+6*len(mapped['nodes'][node]),color='#318a87',alpha=.7)
                ax.scatter(*space.lens[~mapped['covered']].T,marker='x',s=20,color='#24364c')
                ax.set(title=f'{label} · {int(mapped["covered"].sum())}/{len(self.ids)} covered',xlabel='Lens 1',ylabel='Lens 2')
            finish(fig,'mapper','Mapper node size shows support. Crosses indicate uncovered patients.')
        consensus = pd.DataFrame(self.tables['consensus'])
        support = pd.DataFrame(self.tables['support'])
        if not consensus.empty and consensus.level.eq('INTER_REPRESENTATION/COMMON').any():
            fig,axes = plt.subplots(1,2,figsize=(9,4))
            for ax,frame,field,label in zip(axes,[consensus,support],['co_membership_hard','hard_weight'],
                                            ['Hard co-membership','Pair weight']):
                part = frame.loc[frame.level.eq('INTER_REPRESENTATION/COMMON'),field]
                a,b = np.triu_indices(len(self.ids))
                matrix = np.full((len(self.ids),len(self.ids)),np.nan)
                matrix[a,b] = matrix[b,a] = part.to_numpy()
                image = ax.imshow(np.ma.masked_invalid(matrix),cmap='viridis',vmin=0,vmax=1,interpolation='none')
                ax.set(title=label,xticks=[],yticks=[])
                fig.colorbar(image,ax=ax)
            finish(fig,'consensus','Common-feature consensus and valid-pair support')
        controls = pd.DataFrame([*self.tables['controls'],*self.tables['ablations']])
        if 'mapper_coverage' in controls or 'coverage_eligible' in controls:
            fig,ax = plt.subplots(figsize=(10,4))
            for field in ('mapper_coverage','coverage_eligible'):
                if field not in controls:
                    controls[field] = np.nan
            values = controls.coverage_eligible.fillna(controls.mapper_coverage)
            eligible = controls.assign(fraction=values).dropna(subset=['fraction'])
            labels = eligible.groupby('kind',sort=True).fraction.agg(['mean','size'])
            if len(labels):
                ax.bar(np.arange(len(labels)),labels['mean'],color='#318a87')
                ax.set_xticks(np.arange(len(labels)),[f'{x}\n(n={count})' for x,count in labels['size'].items()],rotation=25,ha='right')
            ax.set(ylabel='Mean eligible coverage',ylim=(0,1))
            finish(fig,'controls','Negative controls and feature ablations')
        return generated

    def run(self, directory, historical, old_controls, old_experiments, figure_dir, figure_prefix, mapper_grid):
        self.grid = mapper_grid
        def phase(name, function, *args):
            started = monotonic()
            print(f'Graph02 phase {name} start',flush=True)
            try:
                return function(*args)
            finally:
                print(f'Graph02 phase {name} elapsed_s={monotonic()-started:.2f}',flush=True)
        phase('preflight',self.preflight)
        if self.protocol.includes('reconstruction'):
            phase('benchmark',self.benchmark)
        phase('representations',self.representations,historical)
        if self.protocol.includes('observation'):
            phase('observation',self.observation)
        if self.protocol.includes('stability'):
            phase('sampling',self.sampling)
            controls = [r for r in old_experiments if r['kind'] in {
                'observation_control','observation_panel_sensitivity','administrative_stratum','administrative_control'}]
            phase('perturbations',self.perturbations,[*old_controls,*controls],
                  [r for r in old_experiments if 'ablation' in r['kind']])
            phase('consensus',self.consensus)
        return phase('write',self.write,directory,figure_dir,figure_prefix)
