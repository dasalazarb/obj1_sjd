"""Exploratory corrected representation/imputation Screen; never a clinical release."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pandas as pd
from . import s02_legacy as legacy
from .s02_observed_scaling import ObservedR0
from .s02_reconstruction import TypedImputer, COMMON_METHODS
from .s02_reconstruction_data import NotEstimable, encode_completed, fingerprint
from .s02_reconstruction_run import ReconstructionStudy
from .s02_feature_registry import construct_weights
from .s02_focused_geometry import fit_geometry, pca_space, pca_qc, require, QC_DOMAINS
from .s02_demography_ablation import DEMOGRAPHIC_LINEAGE

REPS = ('R0','R1','R2','R3','R4')
METHODS = ('I0','I1','I2','I3','I4','I5','I6')


class SupplementaryModel(ObservedR0):
    """Same observed preprocessing; wider typed imputation sensitivity."""
    def fit_imputer(self, method, seed):
        if method not in COMMON_METHODS or self.scaler.pending:
            raise NotEstimable('SUPPLEMENTARY_IMPUTER_OR_TRANSFORMATION_NOT_ESTIMABLE')
        return TypedImputer(method,self.settings,seed).fit(self.panel.bundle)


def frozen_native(frozen, corrected, feature_table, rep):
    """Recover exact eligible historical native panel from the verified snapshot.

    No re-selection, no approximation, no new sources outside the frozen bundle.
    Compare historical feature fingerprint BEFORE removing demographic lineage.
    """
    part = feature_table.loc[feature_table.panel.eq(rep)].copy()
    require(len(part)>0 and part.feature.is_unique and part.feature_set_id.nunique()==1,
            'NATIVE_FEATURE_MANIFEST_MISSING_OR_AMBIGUOUS')
    eligible = part.eligible.astype(str).str.lower().isin(['true','1','1.0'])
    part = part.loc[eligible].sort_values('feature')
    require(len(part)>0 and part.encoded.notna().all(), 'NATIVE_EMPTY_OR_UNENCODED')
    columns = [name for names in part.encoded for name in names.split('|')]
    require(len(columns)==len(set(columns)) and set(columns)<=set(frozen.encoded),
            'NATIVE_NOT_RECONSTRUCTIBLE_FROM_FROZEN_SNAPSHOT')
    bundle = frozen.bundle.project(columns)
    require(set(bundle.metadata.index)==set(part.feature), 'NATIVE_SOURCE_IDENTITY_MISMATCH')
    bundle = bundle.slice(columns=part.feature.tolist())
    require(ReconstructionStudy.feature_id(bundle)==part.feature_set_id.iloc[0],
            'NATIVE_HISTORICAL_FINGERPRINT_MISMATCH')
    # Only approved, non-demographic sources from the corrected frozen universe.
    retained = [s for s in bundle.values if s in corrected.bundle.values]
    omitted = set(bundle.values)-set(retained)
    require(all(bundle.metadata.at[s,'domain']=='DEMOGRAPHY' for s in omitted),
            'NATIVE_NONDEMOGRAPHIC_SOURCE_OUTSIDE_APPROVED_UNIVERSE')
    bundle = bundle.slice(columns=retained)
    selected = [x for x in corrected.encoded if x in columns]
    registry = corrected.registry.loc[corrected.registry.feature.isin(selected)].copy()
    require(set(selected)==set(registry.feature) and
            set(selected)=={x for names in bundle.metadata.encoded for x in names},
            'NATIVE_CORRECTED_ENCODING_MISMATCH')
    require(not registry[['feature','source_column','derivation_group']].fillna('').astype(str)
            .agg(' '.join,axis=1).str.contains(DEMOGRAPHIC_LINEAGE).any(),
            'NATIVE_DEMOGRAPHIC_LINEAGE')
    require(len(selected)>=2, 'NATIVE_TOO_FEW_FEATURES')
    return replace(corrected,bundle=bundle,encoded=selected,registry=registry,
                   families={x:corrected.families[x] for x in selected})


def family_group_matrix(scaled, panel):
    """R1: observed transform once, then construct weights, subgroup and family sigma."""
    meta = panel.registry.set_index('feature').loc[scaled.columns]
    weights = construct_weights(panel.registry,scaled.columns)
    matrix = scaled.mul(pd.Series(weights))
    audit=[]
    def normalize(names,level,label):
        sigma=legacy._first_singular_value(matrix.loc[:,names].to_numpy(),str(label))
        matrix.loc[:,names]=matrix.loc[:,names]/sigma if sigma else 0.
        audit.append(dict(level=level,block=str(label),n_features=len(names),
                          sigma1_before_weighting=sigma,weight_applied=1./sigma if sigma else 0.))
        return sigma
    lab=meta.loc[meta.technical_family.eq('LAB')]
    require(len(lab)>0 and 'lab_group' in lab and 'lab' in lab
            and lab.lab_group.notna().all() and lab.lab_group.astype(str).str.strip().ne('').all()
            and lab.lab.notna().all() and lab.lab.astype(str).str.strip().ne('').all(),
            'R1_FROZEN_LAB_GROUP_MAPPING_UNAVAILABLE')
    require(lab.groupby('lab').lab_group.nunique().le(1).all(),'R1_AMBIGUOUS_LAB_GROUP')
    active=sum(normalize(p.index.tolist(),'LAB_GROUP',g)>0 for g,p in lab.groupby('lab_group'))
    require(active>0,'R1_NO_ACTIVE_LAB_GROUPS')
    for family,part in meta.groupby('technical_family'):
        normalize(part.index.tolist(),'FAMILY',family)
    require(np.linalg.matrix_rank(matrix.to_numpy())>=2,'R1_INSUFFICIENT_RANK')
    return matrix,pd.DataFrame(audit)


def applicability(model, rep, method):
    if rep=='R4':
        if not model.panel.bundle.metadata.kind.eq('nominal').any():
            return 'NOT_APPLICABLE','FAMD_NO_NOMINAL_AFTER_DEMOGRAPHY'
        return 'NOT_ESTIMABLE','CORRECTED_FAMD_NOMINAL_CONTRACT_NOT_VALIDATED'
    if method=='I5':
        return ('NOT_APPLICABLE','GOWER_NOT_FACTORIAL') if rep=='R3' else (
            'NOT_ESTIMABLE','CORRECTED_NATIVE_COMPLETION_NOT_VALIDATED')
    # The v2.4 Gower adapter requires one source per construct and all five
    # expected domains. Do not silently count redundant or nominal columns.
    if rep=='R3':
        meta=model.panel.bundle.metadata
        if meta.kind.eq('nominal').any() or not meta.construct.is_unique or not meta.encoded.map(len).eq(1).all():
            return 'NOT_ESTIMABLE','GOWER_FROZEN_TYPED_CONSTRUCT_CONTRACT'
    return None


def geometry(model,rep,method,seed,draw):
    if rep!='R1':
        return fit_geometry(model,rep,method,seed,draw)
    panel=model.panel
    imp=model.fit_imputer(method,seed)
    complete=imp.transform(panel.bundle,draw=draw)
    raw=encode_completed(panel.bundle,complete.values,panel.encoded)
    require(np.isfinite(raw.to_numpy()).all(),'INCOMPLETE_TYPED_REPRESENTATION')
    scaled=model.scaler.transform(raw)
    matrix,weights=family_group_matrix(scaled,panel)
    space,pca=pca_space(raw,matrix,weights,panel.config)
    space.method='observed_lab_group_MFA'
    qc,contributions,domains=pca_qc(matrix,pca,model.scaler.audit,QC_DOMAINS)
    return space,qc,{'feature_contribution.csv':contributions,'domain_contribution_by_pc.csv':domains,'block_weights.csv':weights}
