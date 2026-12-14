"""Typed baseline inputs, observation evidence, and support for Graph02."""
from dataclasses import dataclass, field, replace
import hashlib
import json
import re

import numpy as np
import pandas as pd

from src.studies.graph._feature_catalog import clean
from src.studies.graph._baseline_preparation import DISCRETE
from . import s02_legacy as legacy

REPRESENTATIONS = ('R0', 'R1', 'R2', 'R3', 'R4')
APPLICABILITY = {'APPLICABLE', 'NOT_APPLICABLE', 'UNKNOWN'}
MISSING_REASONS = {'OBSERVED', 'NOT_APPLICABLE', 'PROTOCOL_DESIGN', 'VISIT_TYPE',
                   'POTENTIALLY_INFORMATIVE', 'INDETERMINATE'}


class NotEstimable(ValueError):
    """A prespecified statistical or input-support gate failed."""


def fingerprint(*parts):
    payload = json.dumps(parts, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def child_seed(seed, *parts):
    return int(fingerprint(seed, *parts)[:8], 16)


@dataclass(frozen=True)
class ClinicalInputBundle:
    values: pd.DataFrame
    metadata: pd.DataFrame
    applicability: pd.DataFrame
    opportunity: pd.DataFrame
    reasons: pd.DataFrame
    _observed: pd.DataFrame = field(init=False,repr=False)

    def __post_init__(self):
        x = self.values
        if x.index.has_duplicates or x.index.hasnans or x.columns.has_duplicates:
            raise ValueError('DUPLICATE_OR_MISSING_CLINICAL_AXIS')
        if not self.metadata.index.equals(x.columns):
            raise ValueError('MISALIGNED_FEATURE_METADATA')
        for matrix in (self.applicability, self.opportunity, self.reasons):
            if not matrix.index.equals(x.index) or not matrix.columns.equals(x.columns):
                raise ValueError('MISALIGNED_OBSERVATION_EVIDENCE')
        if not self.applicability.isin(APPLICABILITY).all().all():
            raise ValueError('INVALID_APPLICABILITY')
        if not (self.opportunity.isna() | self.opportunity.isin([True, False])).all().all():
            raise ValueError('INVALID_COLLECTION_OPPORTUNITY')
        if not self.reasons.isin(MISSING_REASONS).all().all():
            raise ValueError('INVALID_MISSING_REASON')
        if (x.notna() & self.applicability.eq('NOT_APPLICABLE')).any().any():
            raise ValueError('OBSERVATION_APPLICABILITY_CONFLICT')
        if not self.reasons.eq('OBSERVED').equals(x.notna()):
            raise ValueError('OBSERVATION_REASON_CONFLICT')
        if not self.reasons.eq('NOT_APPLICABLE').equals(self.applicability.eq('NOT_APPLICABLE')):
            raise ValueError('MISSING_REASON_APPLICABILITY_CONFLICT')
        object.__setattr__(self,'_observed',x.notna())
        for name, feature in self.metadata.iterrows():
            observed = x[name].dropna()
            if feature.kind == 'continuous':
                if not pd.api.types.is_numeric_dtype(x[name]) or not np.isfinite(observed).all():
                    raise ValueError('INVALID_CONTINUOUS_FEATURE')
            elif feature.kind not in {'binary', 'nominal'} | DISCRETE or not observed.isin(feature.levels).all():
                raise ValueError('INVALID_TYPED_FEATURE')

    @property
    def observed(self):
        """Return an independent copy of the original observation indicators."""
        return self._observed.copy()

    def eligible(self, allow_unknown=True):
        applicable = self.applicability.ne('NOT_APPLICABLE') if allow_unknown else self.applicability.eq('APPLICABLE')
        return applicable & ~self.reasons.isin(['PROTOCOL_DESIGN', 'VISIT_TYPE'])

    def slice(self, rows=None, columns=None):
        rows = self.values.index if rows is None else rows
        columns = self.values.columns if columns is None else columns
        return ClinicalInputBundle(
            self.values.loc[rows, columns], self.metadata.loc[columns],
            self.applicability.loc[rows, columns], self.opportunity.loc[rows, columns],
            self.reasons.loc[rows, columns],
        )

    def project(self, encoded_features):
        """Retain source variables with their exact selected encoding columns."""
        chosen = set(encoded_features)
        meta = self.metadata.copy()
        for source, row in meta.iterrows():
            include = tuple(i for i,name in enumerate(row.encoded) if name in chosen)
            meta.at[source,'encoded'] = tuple(row.encoded[i] for i in include)
            if row.kind=='nominal':
                meta.at[source,'encoding'] = tuple(row.encoding[i] for i in include)
        columns = meta.index[meta.encoded.map(bool)]
        return replace(self.slice(columns=columns),metadata=meta.loc[columns])

    def hide(self, hidden):
        if not hidden.index.equals(self.values.index) or not hidden.columns.equals(self.values.columns):
            raise ValueError('MISALIGNED_EVALUATION_MASK')
        if (hidden & ~self.observed).any().any():
            raise ValueError('HIDDEN_TARGET_NOT_OBSERVED')
        return replace(self, values=self.values.mask(hidden), reasons=self.reasons.mask(hidden, 'INDETERMINATE'))

    def support(self):
        eligible = self.eligible()
        rows = []
        for name in self.values:
            observed = eligible[name] & self.observed[name]
            n = int(eligible[name].sum())
            x = self.values.loc[observed, name]
            rows.append(dict(feature=name, n_eligible=n, n_observed=int(observed.sum()),
                             observed_fraction=float(observed.sum() / n) if n else np.nan,
                             n_levels=x.nunique(), n_not_applicable=int(self.applicability[name].eq('NOT_APPLICABLE').sum()),
                             n_unknown=int(self.applicability[name].eq('UNKNOWN').sum()),
                             variance=float(x.var()) if self.metadata.at[name, 'kind']=='continuous' and len(x)>1 else np.nan))
        return pd.DataFrame(rows, columns=['feature', 'n_eligible', 'n_observed', 'observed_fraction',
                                          'n_levels', 'n_not_applicable', 'n_unknown', 'variance']).set_index('feature')


def make_bundle(values, metadata, *, applicability=None, opportunity=None, reasons=None):
    """Unknown collection opportunities remain nullable, independently of applicability."""
    default = dict(index=values.index, columns=values.columns)
    applicability = pd.DataFrame('UNKNOWN', **default).mask(values.notna(), 'APPLICABLE') if applicability is None else applicability
    opportunity = pd.DataFrame(pd.NA, dtype='boolean', **default) if opportunity is None else opportunity
    if reasons is None:
        reasons = pd.DataFrame('INDETERMINATE', **default).mask(values.notna(), 'OBSERVED')
        reasons = reasons.mask(applicability.eq('NOT_APPLICABLE'), 'NOT_APPLICABLE')
    return ClinicalInputBundle(values.copy(deep=True), metadata.copy(deep=True), applicability.copy(),
                               opportunity.copy(), reasons.copy())


def typed_panel(values, registry, baseline, columns, evidence=None):
    """Recover source variables from Graph01's QC'd encoded baseline panel."""
    meta = registry.set_index('feature').loc[list(columns)]
    index = pd.Index(baseline.patient_id, name='patient_id')
    typed, metadata = {}, []
    for source, group in meta.groupby('source_column', sort=True):
        feature = group.iloc[0]
        names = tuple(group.index)
        enc = str(feature.encoding)
        levels = ()
        if enc.startswith('one_hot'):
            valid = values.loc[:, list(names)].notna().all(axis=1)
            if 'category' in group and group.category.notna().all():
                encoding = tuple(group.category)
                levels = tuple(sorted(encoding))
                block = values.loc[:,list(names)]
                categories = np.asarray(encoding, dtype=object)
                codes = block.fillna(0).to_numpy().argmax(axis=1)
                valid &= block.sum(axis=1).eq(1)
                numeric = pd.Series(categories[codes], index=values.index, dtype='string').where(valid)
            else:
                tokens = clean(baseline[source]).where(valid)
                levels = tuple(sorted(clean(baseline[source]).dropna().unique()))
                mapping = {name: level for level in levels for name in names
                           if name == source + '__cat_' + re.sub(r'[^a-z0-9]+', '_', level)}
                encoding = tuple(mapping[name] for name in names)
                numeric = tokens.astype('string')
            kind = 'nominal'
        else:
            if len(names) != 1:
                raise ValueError('AMBIGUOUS_SOURCE_ENCODING')
            numeric = values[names[0]]
            kind = enc if enc in {'binary'} | DISCRETE else 'continuous'
            levels = (0., 1.) if kind == 'binary' else tuple(sorted(numeric.dropna().unique())) if kind in DISCRETE else ()
            encoding = ()
        typed[source] = pd.Series(numeric.array, index=index)
        metadata.append(dict(feature=source, kind=kind, levels=levels, encoded=names, encoding=encoding,
                             family=feature.technical_family, domain=feature.clinical_domain,
                             role=feature.role, units=feature.unit, valid_lower=feature.get('valid_lower'),
                             valid_upper=feature.get('valid_upper'),
                             construct=feature.get('derivation_group', source),
                             subdomain=feature.get('subdomain', feature.clinical_domain)))
    frame = pd.DataFrame(typed, index=index)
    meta = pd.DataFrame(metadata, columns=['feature', 'kind', 'levels', 'encoded', 'encoding',
                                           'family', 'domain', 'role', 'units', 'construct', 'subdomain', 'valid_lower', 'valid_upper']).set_index('feature')
    if evidence is None:
        return make_bundle(frame, meta)
    return make_bundle(frame, meta, **{name: matrix.loc[index, frame.columns] for name, matrix in evidence.items()})


def encode_completed(bundle, completed, selected):
    """Re-expand only the original selected dummy levels with the exact Graph01 mapping."""
    columns = {}
    for source, feature in bundle.metadata.iterrows():
        series = completed[source]
        if feature.kind != 'nominal':
            columns[feature.encoded[0]] = series.astype(float)
        else:
            for name, level in zip(feature.encoded, feature.encoding):
                columns[name] = series.eq(level).astype('Float64').where(series.notna()).astype(float)
    return pd.DataFrame(columns, index=completed.index).loc[:, list(selected)]


def select_panels(values, families, config, manifest, registry):
    """Run the original coverage/redundancy selection before reconstruction."""
    panels = {}
    # Baseline biological context (e.g. sex) remains where the historical
    # discovery policy includes it. Administrative design and outcomes do not.
    forbidden = set(registry.loc[registry.role.isin({
        'administrative_confounder', 'post_baseline_outcome', 'independent_baseline_anchor',
    }), 'feature'])
    allowed = set(registry.loc[registry[
        'clinically_approved' if config['analysis_mode']=='clinical_release'
        else 'exploratory_technical_eligible'], 'feature'])
    for representation in REPRESENTATIONS:
        candidates = {k: v for k, v in values.items() if k not in forbidden
                      and (representation != 'R2' or k in allowed)}
        scenario = 'S4' if representation == 'R1' else 'S3'
        try:
            chosen, _, _ = legacy.select_features(candidates, families, scenario, config, manifest)
        except ValueError as exc:
            if 'fewer than two features after selection' not in str(exc):
                raise
            chosen = ()
        panels[representation] = tuple(chosen)
    return panels


def supported_columns(bundle, settings):
    summary = bundle.support()
    ok = ((summary.n_observed >= settings['min_observations'])
          & (summary.observed_fraction >= settings['min_fraction'])
          & (summary.n_levels >= 2))
    return list(summary.index[ok])



def complete_i0(bundle, selected):
    """Common deterministic typed I0 for Graph01 and the frozen Graph02 reference."""
    from .s02_reconstruction import TypedImputer

    settings = {'min_observations':1, 'min_fraction':0., 'allow_unknown':True}
    result = TypedImputer('I0', settings, 0).fit(bundle).transform(bundle)
    encoded = encode_completed(bundle, result.values, selected)
    if not np.isfinite(encoded.to_numpy()).all():
        raise NotEstimable('INCOMPLETE_TYPED_I0_REFERENCE')
    return result.values, encoded
