from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from src._internal.studies.graph.stage02.s02_focused_decision import (
    permute_observed, summarize, null_maximum, null_gate, i3_matching, cross_match, selection)
from src._internal.studies.graph.stage02.s02_focused_geometry import hierarchical_matrix, gower_observed
from src._internal.studies.graph.stage02.s02_reconstruction_data import make_bundle
from src._internal.studies.graph.stage02.s02_observed_scaling import ObservedR0
from tests.test_graph02_observed_scaling import make_panel


def test_permutation_preserves_mask_and_marginal():
    panel=make_panel({'a':[1,2,np.nan,4,5],'b':[5,np.nan,3,2,1]})
    a=panel.bundle
    b=permute_observed(a,10)
    pd.testing.assert_frame_equal(a.observed,b.observed)
    pd.testing.assert_frame_equal(a.reasons,b.reasons)
    pd.testing.assert_frame_equal(a.applicability,b.applicability)
    for c in a.values:
        assert sorted(a.values[c].dropna())==sorted(b.values[c].dropna())


def test_exact_gates_and_null_fail_closed():
    rows=summarize([{0,1,2,3}],[
        dict(status='PASS',positions=[0,1,2,3],regions=[[0,1,2,3]] if i<20 else [])
        for i in range(25)],25)
    assert rows[0]['S'] and rows[0]['stability']==.8
    maxima=[dict(valid=True,maximum=.79)]*20
    assert null_gate(.8,maxima)==(True,1/21)
    assert not null_gate(.79,maxima)[0]
    assert not null_gate(.8,maxima[:-1])[0]
    assert null_maximum({'R0':dict(valid=True,stability=rows)},['R0','R2'])['maximum']==1.
    assert null_maximum({'R0':dict(valid=True,stability=rows)},['R0'])['maximum']==.8


def test_cross_matching_no_transitive_merging():
    a={'R0':[{0,1,2,3}],'R2':[{2,3,4,5}],'R3':[{4,5,6,7}]}
    b={r:[0] for r in a}
    rows=cross_match(b,a)
    assert not any(r['concordant'] for r in rows)
    a['R2']=[{0,1,2,3,4,5,6,7}]
    rows=cross_match(b,a)
    assert sum(r['concordant'] for r in rows)==2
    assert not next(r for r in rows if r['rep_a']=='R0' and r['rep_b']=='R3')['concordant']
    assert selection([],[],False)['status']=='INCONCLUSIVE'
    assert selection([],[],True)['status']=='NO_REGION_MEETING_CRITERIA'


def test_hierarchy_keeps_order_and_normalizes_domains():
    x=pd.DataFrame({'a':[1.,2.,3.],'b':[3.,2.,1.],'c':[4.,2.,1.]})
    meta=pd.DataFrame(dict(clinical_domain=['X','Y','Y'],subdomain=['x','y','y'],
                           derivation_group=['a','b','c']),index=x.columns)
    z,w=hierarchical_matrix(x,meta)
    assert z.columns.equals(x.columns)
    for _,part in meta.groupby('clinical_domain'):
        assert np.linalg.svd(z[part.index],compute_uv=False)[0]==pytest.approx(1.)


def test_gower_range_observed_and_zero_constant():
    names=['a','b','c','d','e','constant']
    domains=dict(zip(names,['IMMUNOLOGY','SYSTEMIC_LABS','GLANDULAR','IMAGING','SYMPTOMS_QOL','IMAGING']))
    panel=make_panel({n:([1.,2.,3.,4.,5.] if n!='constant' else [2.]*5) for n in names},domains=domains)
    model=ObservedR0(panel,{'a':{'decision':'OBSERVED_LOG_APPROVED'}})
    completed=panel.bundle.values.copy()
    completed.loc[0,'b']=100
    d,audit=gower_observed(model,completed)
    np.testing.assert_allclose(d,d.T)
    assert d.min()==0 and d.max()<=1 and audit.distance_share.sum()==pytest.approx(1.)
    assert not audit.set_index('encoded').at['constant','active']
    assert audit.set_index('encoded').at['b','n_saturated_pairs']>0
    assert completed.loc[0,'b']==100


def test_unmatched_i3_counts_as_zero():
    rows=i3_matching([{0,1,2},{3,4,5}],[{0,1,2}])
    assert [r['jaccard'] for r in rows]==[1.,0.]
