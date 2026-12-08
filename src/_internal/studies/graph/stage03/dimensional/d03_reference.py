"""Allowlisted replay of the frozen baseline inputs. Never load topology or outcomes."""
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.studies.graph._baseline_preparation import FORBIDDEN
from src.studies.graph._pipeline import digest
from ...stage02.s02_focused_geometry import gower_observed
from ...stage02.s02_reconstruction_data import fingerprint
from .d03_geometry import GeometryModel, MFA, encode

focused = import_module('src.studies.graph.02_graph_focused_structural_screen')
supplement = import_module('src.studies.graph.02_graph_supplementary_screen')
entry = focused.entry
support = entry.support
ROOT = entry.ROOT
DEFAULTS = {
    'release_dir': support.RELEASE,
    'original_dir': entry.diagnosis.OUTPUT.with_name('phase_a'),
    'prior_c': entry.OUTPUT / '26f3764c7e787c0c338dfa0f',
    'prior_d': entry.OUTPUT.with_name('phase_d') / '02a461e0bb7b206147fedd4d',
    'focused_dir': focused.OUTPUT / 'screen' / 'ada49f8547f7a241ea640a5d',
    'supplement_dir': supplement.OUTPUT / 'screen' / '0aa49a813b80e1b803738dc8',
    'scaling_review': entry.DEFAULT_REVIEW,
}


class BaselineRelease(support.Release):
    files = {support.MANIFEST, support.GRAPH03_MANIFEST, support.TABLES['features'],
             support.TABLES['attempts'], support.PARQUETS['observed'], '02_baseline_selection.csv',
             '02_graph_clinical_domain_registry.csv', '02_graph_baseline_raw.csv'}

    def read(self, name, **options):
        support.require(name in self.files, 'REFERENCE_ARTIFACT_NOT_ALLOWLISTED')
        checked_path(self.path, name)
        if name == '02_graph_baseline_raw.csv':
            select = options.get('usecols')
            support.require(callable(select), 'BASELINE_PROJECTION_REQUIRED')
            options['usecols'] = lambda column: select(column) and not FORBIDDEN.search(column)
        if name == support.PARQUETS['observed']:
            path = self.path / name
            companion = self.compatibility.get('reconstruction_v2', {})
            expected = {hashes[name] for hashes in (
                self.hashes, self.compatibility.get('baseline_artifacts', {}),
                self.compatibility.get('sha256_by_artifact', {}),
                companion.get('sha256_by_current_artifact', {}),
            ) if name in hashes}
            support.require(expected == {digest(path)}, 'UNVERIFIED_OBSERVATION_ARTIFACT')
            self.verified.add(name)
            columns = ['patient_id', 'feature', 'observed', 'applicability',
                       'collection_opportunity', 'missing_reason']
            return pd.read_parquet(path, columns=columns).astype({'patient_id': 'string'})
        return super().read(name, **options)


def checked_path(directory, name):
    path = directory / name
    support.require(path.resolve().is_relative_to(directory.resolve()) and path.is_file(),
                    'MISSING_OR_UNSAFE_REFERENCE_ARTIFACT:' + name)
    return path


def verified_json(directory, name, manifest):
    path = checked_path(directory, name)
    support.require(manifest['artifact_sha256'].get(name) == digest(path), 'REFERENCE_ARTIFACT_MISMATCH:' + name)
    return focused.read_json(path)


def verified_csv(directory, name, manifest):
    path = checked_path(directory, name)
    support.require(manifest['artifact_sha256'].get(name) == digest(path), 'REFERENCE_ARTIFACT_MISMATCH:' + name)
    return pd.read_csv(path, float_precision='round_trip')


def reference(paths):
    release = BaselineRelease(paths['release_dir'])
    manifest = release.manifest
    support.require(manifest['seed'] == 20261130 and manifest['dependencies'] == support.dependency_versions(),
                    'FROZEN_SCALING_SEED_OR_DEPENDENCY_MISMATCH')
    row = support.experiment(release.read(support.TABLES['attempts']), 'I0', 0)
    expected = fingerprint(manifest['run_id'], manifest['cohort_id'], 'values',
                           dict(representation='R0', method='I0', panel='NATIVE', draw=0), row.feature_set_id)
    support.require(row.experiment_id == expected[:24], 'FROZEN_EXPERIMENT_FINGERPRINT_MISMATCH')
    ref = SimpleNamespace(row=row)
    obs = support.observation(release)
    _, selection = support.baseline_reassignment(release, obs.observed.index)
    historical = support.frozen_panel(release, obs, ref, *support.panel_features(obs, ref),
                                      selection, support.Results())
    support.require(not release.unhashed - {support.GRAPH03_MANIFEST}, 'UNVERIFIED_FROZEN_INPUTS')
    provenance = {name: digest(release.path / name) for name in sorted(release.verified | {support.GRAPH03_MANIFEST})}

    review_path = paths['scaling_review']
    review = entry.load_review(review_path)
    support.require(review['domain_gate']['approved'], 'SCALING_DOMAIN_REVIEW_NOT_APPROVED')
    base, _ = entry.prepare_reference((None, None, historical), review)
    model = GeometryModel(base.panel, base.reviews)
    bundle = model.panel.bundle
    support.require(bundle.values.shape == (159, 103) and len(model.panel.encoded) == 103
                    and bundle.metadata.construct.is_unique and bundle.metadata.encoded.map(len).eq(1).all()
                    and not bundle.metadata.kind.eq('nominal').any()
                    and not any(FORBIDDEN.search(name) for name in [*bundle.values, *model.panel.encoded])
                    and len(model.reviews) == 19 and model.scaler.policy == entry.POLICY,
                    'COMMON_IDENTITY_MISMATCH')
    phase_a = paths['original_dir']
    summary_name = entry.diagnosis.SUMMARY
    summary = focused.read_json(checked_path(phase_a, summary_name))
    support.require(summary['release_id'] == support.RELEASE_ID and summary['experiment_id'] == row.experiment_id
                    and summary['status'] == 'PASS_AWAITING_INVESTIGATOR_REVIEW' and summary['n_mapper_refits'] == 0,
                    'PHASE_A_IDENTITY_MISMATCH')
    provenance.update({f'phase_a/{name}': digest(checked_path(phase_a, name))
                       for name in (summary_name, entry.diagnosis.CSV)})
    phase_a_hashes = {name: provenance[f'phase_a/{name}'] for name in (summary_name, entry.diagnosis.CSV)}
    for key in ('prior_c', 'prior_d', 'focused_dir', 'supplement_dir'):
        path = checked_path(paths[key], 'run_manifest.json')
        data = focused.read_json(path)
        provenance[key] = digest(path)
        if key in ('prior_c', 'prior_d'):
            support.require(data['source_release_sha256'] == provenance[support.MANIFEST]
                            and data['review_sha256'] == digest(review_path)
                            and data['training_id'] == model.scaler.training_id and data['status'] == 'PASS'
                            and data['original_diagnosis_sha256'] == phase_a_hashes
                            and data['clinical_release'] is False,
                            'PHASE_C_D_IDENTITY_MISMATCH')
        elif key == 'focused_dir':
            decision = verified_json(paths[key], 'region_selection.json', data)
            support.require(data['graph03_defining'] is False and data['profile'] == 'screen'
                            and decision['status'] == 'INCONCLUSIVE' and decision['outcome_access'] is False,
                            'FOCUSED_SCREEN_CONTRACT_MISMATCH')
            provenance['focused_dir/region_selection.json'] = data['artifact_sha256']['region_selection.json']
        else:
            state = verified_json(paths[key], 'supplementary_status.json', data)
            support.require(state['status'] == 'SUPPLEMENTARY_COMPLETE' and state['graph03_defining'] is False
                            and state['outcome_access'] is False, 'SUPPLEMENT_CONTRACT_MISMATCH')
            qc = verified_csv(paths[key], 'representation_qc.csv', data)
            for name in ('supplementary_status.json', 'representation_qc.csv'):
                provenance[f'supplement_dir/{name}'] = data['artifact_sha256'][name]
    # I0 seed is the historical supplementary anchor seed, shared by R2 and R3.
    seed = supplement.fit_seed(model, 'I0', 0)
    raw = encode(model, model.fit_imputer('I0', seed), bundle, 0)
    mfa = MFA.fit(model, raw)
    _, mass = gower_observed(model, raw)
    for rep, replay in {
        'R2': {key: mfa.qc[key] for key in ('n_components', 'explained_fraction', 'max_construct_share')},
        'R3': dict(n_active=mass.active.sum(), max_distance_share=mass.distance_share.max()),
    }.items():
        saved = qc.loc[qc.representation.eq(rep) & qc.panel.eq('COMMON') & qc.method.eq('I0') & qc.draw.eq(0)]
        support.require(len(saved) == 1 and saved.iloc[0].status == 'PASS'
                        and all(np.isclose(value, saved.iloc[0][key], rtol=1e-8, atol=1e-10)
                                for key, value in replay.items()), 'HISTORICAL_REPLAY_MISMATCH:' + rep)
    provenance['scaling_review'] = digest(review_path)
    return model, raw, mfa, dict(sha256=provenance, historical_replay='COMPLETE',
                                 n_patients=159, n_constructs=103, n_encoded=103,
                                 r2_replay=mfa.qc, policy=model.scaler.policy, outcome_access=False)
