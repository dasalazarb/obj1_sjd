"""Current Graph02 artifact contract and explicit historical release validation."""
from pathlib import Path
import json
from src.studies.graph._pipeline import digest, config_path, stage_destinations

NODE_FILES = dict(membership='02_node_membership.parquet', nodes='02_node_stability.csv',
             edges='02_edge_stability.csv', support='02_edge_support.parquet',
             patients='02_patient_topology.parquet', audit='02_node_resampling_audit.parquet',
             comparison='02_method_comparison.csv', geometry='02_graph_frozen_geometry.parquet',
             nonedges='02_graph_nearest_non_edges.csv')
SCHEMA='graph02_release_v1'
STATUSES={'VALIDATED_TOPOLOGICAL_STRUCTURE','PARTIAL_OR_EXPLORATORY','NO_STABLE_STRUCTURE','QC_FAILED'}
CRITICAL={'membership','feature_roles','baseline_raw','feature_sets','stability','experiment_registry',
          'nodes','edges','community_dictionary','clinical_registry','release_qc'}

CURRENT_SCHEMA = 'graph02_current_v1'
MANIFEST = '02_graph_release_manifest.json'
CURRENT_ARTIFACTS = {'membership':'02_graph_patient_membership.csv','feature_roles':'02_graph_feature_role_manifest.csv',
        'baseline_raw':'02_graph_baseline_raw.csv','feature_sets':'02_graph_feature_sets.csv','stability':'02_graph_community_stability.csv',
        'experiment_registry':'02_graph_experiment_registry.csv','nodes':'02_graph_mapper_nodes.csv','edges':'02_graph_mapper_edges.csv',
        'community_dictionary':'02_graph_community_dictionary.csv','clinical_registry':'02_graph_clinical_domain_registry.csv',
        'mapping_audit':'02_graph_clinical_feature_mapping_audit.csv','comparison_denominators':'02_graph_comparison_denominators.csv',
        'missingness_controls':'02_graph_missingness_control_comparisons.csv','coverage_reasons':'02_graph_coverage_reason_summary.csv',
        'refit_membership':'02_graph_refit_membership.csv','release_qc':'02_graph_release_qc.json','alignment':'02_graph_cross_representation_alignment.csv'}

def resolve_sources(cfg):
    integrated = config_path(cfg['_path'], cfg['paths']['integrated'])
    if not integrated.is_file():
        raise FileNotFoundError(f'Effective Parquet is required: {integrated}')
    return {'integrated': integrated}


def safe_artifact(root,relative):
    path=Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Artifact path must remain inside frozen release')
    target=(Path(root)/path).resolve()
    if not target.is_relative_to(Path(root).resolve()) or not target.is_file():
        raise ValueError('Missing or escaping release artifact')
    return target


def artifact_paths(manifest):
    return CURRENT_ARTIFACTS if manifest['schema_version'] == CURRENT_SCHEMA else manifest['relative_paths']


def validate_release(path, *, expected_sha=None, baseline_only=False, figure_directory=None):
    path=Path(path).resolve()
    if path.is_dir(): path=path/MANIFEST
    if expected_sha and digest(path)!=expected_sha:
        raise ValueError('Release manifest SHA mismatch')
    manifest=json.loads(path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError('Graph02 descriptor must be a JSON object')
    if manifest.get('schema_version') == CURRENT_SCHEMA:
        if expected_sha:
            raise ValueError('A current Graph02 result cannot serve as a historical pin')
        if manifest.get('finalized') is not True or manifest.get('release_status') not in STATUSES - {'QC_FAILED'}:
            raise ValueError('Graph02 is incomplete or QC_FAILED')
        qc = json.loads(safe_artifact(path.parent, CURRENT_ARTIFACTS['release_qc']).read_text())
        if qc.get('primary_qc') != 'PASS' or qc.get('release_status') != manifest['release_status']:
            raise ValueError('Current Graph02 QC mismatch')
        safe_artifact(path.parent, CURRENT_ARTIFACTS['baseline_raw'])
        if 'node_release' in manifest:
            if not manifest.get('reconstruction_v2'):
                raise ValueError('MISSING_NODE_RECONSTRUCTION_INVENTORY')
            validate_node_inventory(path.parent,manifest['node_release'])
        if reconstruction := manifest.get('reconstruction_v2'):
            validate_reconstruction_release(path.parent,reconstruction,baseline_only=baseline_only,
                                            require_mask='node_release' in manifest,
                                            figure_directory=figure_directory)
        if not baseline_only:
            for role in CRITICAL:
                safe_artifact(path.parent, CURRENT_ARTIFACTS[role])
            if manifest['primary_reference_id'] not in manifest['eligible_representation_ids']:
                raise ValueError('Current Graph02 primary representation missing')
            coverage = manifest['coverage']
            if (coverage['n_total'] != manifest['n_patients'] or coverage['n_covered_R0'] != manifest['n_covered']
                    or coverage['n_covered_R0'] + coverage['n_uncovered_R0'] != coverage['n_total']):
                raise ValueError('Current Graph02 coverage denominator mismatch')
        return manifest, path
    required={'schema_version','finalized','run_id','git_commit','study_mode','feature_policy','data_sha256',
              'pharma_profile_sha256','config_sha256','features_sha256','baseline_definition_id','n_patients',
              'n_features','n_covered','method_list','primary_reference_id','eligible_representation_ids',
              'release_status','created_at_utc','relative_paths','sha256_by_artifact','source_inputs','random_seed'}
    if required-set(manifest):
        raise ValueError('Graph02 release manifest is incomplete')
    if manifest.get('schema_version')!=SCHEMA:
        raise ValueError('Unsupported Graph02 release schema')
    if manifest.get('finalized') is not True or manifest.get('release_status') not in STATUSES-{'QC_FAILED'}:
        raise ValueError('Graph02 release is incomplete or QC_FAILED')
    if manifest.get('run_id')!=path.parent.name:
        raise ValueError('Graph02 run ID/path mismatch')
    if not CRITICAL<=manifest.get('relative_paths',{}).keys():
        raise ValueError('Graph02 release lacks critical artifacts')
    hashes=manifest.get('sha256_by_artifact',{})
    for rel in manifest['relative_paths'].values():
        if rel not in hashes: raise ValueError('Critical artifact missing hash')
    for rel,expected in hashes.items():
        if digest(safe_artifact(path.parent,rel))!=expected:
            raise ValueError('Frozen release artifact SHA mismatch: '+rel)
    qc=json.loads(safe_artifact(path.parent,manifest['relative_paths']['release_qc']).read_text())
    if qc.get('release_status')!=manifest['release_status'] or qc.get('primary_qc')!='PASS':
        raise ValueError('Release QC/manifest mismatch')
    if manifest['primary_reference_id'] not in manifest['eligible_representation_ids']:
        raise ValueError('Frozen primary representation missing')
    # Additive v2 diagnostics remain optional for historical v1 releases.
    if 'coverage' in manifest:
        coverage=manifest['coverage']
        if (coverage.get('n_total')!=manifest['n_patients'] or
            coverage.get('n_covered_R0')!=manifest['n_covered'] or
            coverage.get('n_covered_R0',0)+coverage.get('n_uncovered_R0',0)!=coverage.get('n_total')):
            raise ValueError('Coverage denominator/manifest mismatch')
    if 'representations' in manifest and 'R2' in manifest['representations']:
        r2=manifest['representations']['R2']
        if r2.get('status') not in {'COMPLETE','NOT_ESTIMABLE','FAILED'}:
            raise ValueError('Invalid R2 execution status')
        if r2.get('evidence_level') not in {'APPROVED','EXPLORATORY_PROVISIONAL','NOT_ESTIMABLE'}:
            raise ValueError('Invalid R2 evidence level')
        if r2.get('evidence_level')=='APPROVED' and manifest.get('clinical_mapping',{}).get('review_status')!='approved':
            raise ValueError('Clinical mapping approval is not established')
    if manifest.get('missingness_sensitivity',{}).get('enabled'):
        sensitivity=manifest['missingness_sensitivity']
        if sensitivity.get('analysis_role')!='sensitivity' or sensitivity.get('graph03_defining') is not False:
            raise ValueError('Invalid missingness sensitivity role')
        if any(i in manifest['eligible_representation_ids'] for i in sensitivity['statuses']):
            raise ValueError('Missingness sensitivity cannot become a defining representation')
        for item in manifest.get('sensitivity_artifacts',[]):
            if item.get('analysis_role')!='sensitivity' or hashes.get(item['artifact'])!=item['sha256']:
                raise ValueError('Sensitivity artifact checksum/role mismatch')
        if set(sensitivity['artifacts'])!={item['artifact'] for item in manifest.get('sensitivity_artifacts',[])}:
            raise ValueError('Missing sensitivity artifact inventory')
    if 'artifact_inventory' in manifest:
        for item in manifest['artifact_inventory']:
            if hashes.get(item['artifact'])!=item.get('sha256'):
                raise ValueError('Diagnostic inventory SHA mismatch')
            if item.get('shareable_export_allowed') is not False:
                raise ValueError('Graph02 artifact export requires publication review')
    return manifest,path


def validate_factorial_inventory(factorial, defining_ids, staged_paths):
    """Validate the additive sensitivity at publication, without altering release readers."""
    if (factorial['analysis_role']!='sensitivity' or factorial['graph03_defining'] is not False
            or set(factorial['statuses']) & set(defining_ids)):
        raise ValueError('FACTORIAL_SENSITIVITY_CANNOT_DEFINE_GRAPH03')
    hashes = factorial['sha256_by_artifact']
    files = dict(staged_paths)
    if set(factorial['artifacts'])!=set(hashes):
        raise ValueError('INCOMPLETE_FACTORIAL_ARTIFACT_INVENTORY')
    for artifact, expected in hashes.items():
        if artifact not in files or digest(files[artifact])!=expected:
            raise ValueError('FACTORIAL_ARTIFACT_SHA_MISMATCH')


def validate_reconstruction_figures(directory, sidecar, *, figure_directory=None):
    """Validate presentation artifacts in the dedicated figure destination."""
    hashes = sidecar.get('sha256_by_figure', {})
    if not isinstance(hashes, dict):
        raise ValueError('INVALID_GRAPH02_FIGURE_INVENTORY')
    if not hashes:
        return
    directory = Path(directory).resolve()
    root = (Path(figure_directory) if figure_directory is not None
            else stage_destinations(directory).get('figures', directory))
    for name, expected in hashes.items():
        if Path(name).name != name or Path(name).suffix not in {'.png', '.pdf'}:
            raise ValueError('INVALID_GRAPH02_FIGURE_PATH')
        if digest(safe_artifact(root, name)) != expected:
            raise ValueError('GRAPH02_RECONSTRUCTION_FIGURE_SHA_MISMATCH: ' + name)


def validate_reconstruction_release(directory, entry, *, baseline_only=False, require_mask=False,
                                    figure_directory=None):
    """Validate the additive versioned protocol without refitting Graph02."""
    descriptor = safe_artifact(directory,entry['manifest'])
    if digest(descriptor)!=entry['sha256'] or entry.get('graph03_defining') is not False:
        raise ValueError('GRAPH02_RECONSTRUCTION_DESCRIPTOR_MISMATCH')
    sidecar = json.loads(descriptor.read_text())
    if (sidecar.get('schema_version')!='graph02.reconstruction.v2' or
            sidecar.get('reference_config_id') not in {'R0/HISTORICAL_REFERENCE','R0/I0/NATIVE'} or
            sidecar.get('release_status')!=entry['release_status'] or sidecar.get('scientific_status')!=entry['scientific_status']):
        raise ValueError('INVALID_GRAPH02_RECONSTRUCTION_DESCRIPTOR')
    hashes = entry['sha256_by_current_artifact']
    if set(hashes)!=set(CURRENT_ARTIFACTS.values()) or not sidecar.get('sha256_by_artifact'):
        raise ValueError('INCOMPLETE_GRAPH02_RECONSTRUCTION_INVENTORY')
    if require_mask and '02_observation_mask.parquet' not in sidecar['sha256_by_artifact']:
        raise ValueError('MISSING_NODE_OBSERVATION_MASK')
    if not baseline_only:
        hashes = {**hashes,**sidecar['sha256_by_artifact']}
    else:
        baseline = CURRENT_ARTIFACTS['baseline_raw']
        hashes = {baseline:hashes[baseline]}
    for artifact,expected in hashes.items():
        if digest(safe_artifact(directory,artifact))!=expected:
            raise ValueError('GRAPH02_RECONSTRUCTION_ARTIFACT_SHA_MISMATCH: '+artifact)
    if not baseline_only:
        validate_reconstruction_figures(directory, sidecar, figure_directory=figure_directory)


def validate_node_inventory(directory, descriptor):
    hashes = descriptor.get('sha256_by_artifact', {})
    if (descriptor.get('schema_version')!='graph02.mapper.nodes.v1' or descriptor.get('object_type')!='node'
            or descriptor.get('reference_status') not in {'NO_STABLE_REFERENCE','PENDING_REVIEW'}
            or descriptor.get('projection_authorized') is not False or descriptor.get('approved_reference') is not None
            or not descriptor.get('scenario_ids') or set(hashes)!=set(NODE_FILES.values())):
        raise ValueError('INVALID_NODE_RELEASE_CONTRACT')
    for name, sha in hashes.items():
        if digest(safe_artifact(directory,name)) != sha:
            raise ValueError('NODE_ARTIFACT_SHA_MISMATCH: '+name)
