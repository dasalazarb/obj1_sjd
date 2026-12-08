import numpy as np
import pandas as pd
import pytest
from dataclasses import replace
from tests.test_graph02_observed_scaling import make_panel
from src._internal.studies.graph.stage02.s02_supplementary_screen import SupplementaryModel, applicability, family_group_matrix, frozen_native
from src._internal.studies.graph.stage02.s02_reconstruction_data import NotEstimable
from src._internal.studies.graph.stage02.s02_reconstruction_run import ReconstructionStudy


def test_wider_imputer_and_explicit_exclusions():
    p=make_panel({'a':[1.,2.,3.,4.,5.],'b':[2.,3.,4.,5.,6.]})
    m=SupplementaryModel(p,{'a':{'decision':'OBSERVED_LOG_APPROVED'}})
    for method in ('I0','I6'):
        result=m.fit_imputer(method,123).transform(p.bundle)
        pd.testing.assert_frame_equal(result.values,p.bundle.values)
    assert applicability(m,'R4','I0')[0]=='NOT_APPLICABLE'
    assert applicability(m,'R0','I5')[0]=='NOT_ESTIMABLE'
    assert applicability(m,'R3','I5')[0]=='NOT_APPLICABLE'


def test_r1_single_scaling_group_balance():
    p=make_panel({'a':[1.,2.,3.,4.,5.],'b':[2.,4.,3.,7.,1.],'c':[3.,1.,4.,2.,5.]})
    reg=p.registry.assign(lab=['a','b','c'],lab_group=['g1','g1','g2'])
    p=replace(p,registry=reg)
    m=SupplementaryModel(p,{'a':{'decision':'OBSERVED_LOG_APPROVED'}})
    scaled=m.scaler.transform(p.bundle.values)
    z,audit=family_group_matrix(scaled,p)
    assert z.columns.equals(scaled.columns)
    assert np.linalg.svd(z,compute_uv=False)[0]==pytest.approx(1.)
    assert set(audit.level)=={'LAB_GROUP','FAMILY'}
    with pytest.raises(NotEstimable,match='R1_FROZEN_LAB_GROUP'):
        family_group_matrix(scaled,replace(p,registry=reg.drop(columns='lab_group')))


def test_native_identity_must_be_exact():
    p=make_panel({'a':[1.,2.,3.,4.,5.],'b':[2.,4.,3.,7.,1.]})
    fid=ReconstructionStudy.feature_id(p.bundle)
    manifest=pd.DataFrame(dict(panel=['R0','R0'],feature=['a','b'],eligible=[True,True],
                               encoded=['a','b'],feature_set_id=[fid,fid]))
    q=frozen_native(p,p,manifest,'R0')
    assert q.encoded==p.encoded
    with pytest.raises(NotEstimable,match='FINGERPRINT'):
        frozen_native(p,p,manifest.assign(feature_set_id='incorrect'),'R0')


def test_exact_panel_alias_and_nonidentical_evidence():
    from src._internal.studies.graph.stage02.s02_supplementary_screen import canonical_panels
    p=make_panel({'a':[1.,2.,3.,4.,np.nan],'b':[2.,4.,3.,7.,1.]})
    r={'a':{'decision':'OBSERVED_LOG_APPROVED'}}
    a=SupplementaryModel(p,r)
    b=SupplementaryModel(replace(p,bundle=p.bundle.slice()),r)
    unique,aliases=canonical_panels({('R0','COMMON'):a,('R0','NATIVE'):b,('R1','COMMON'):a})
    assert set(unique)=={('R0','COMMON'),('R1','COMMON')}
    assert aliases=={('R0','NATIVE'):('R0','COMMON')}
    opportunity=p.bundle.opportunity.copy()
    opportunity.loc[0,'a']=True
    changed=SupplementaryModel(replace(p,bundle=replace(p.bundle,opportunity=opportunity)),r)
    unique,aliases=canonical_panels({('R0','COMMON'):a,('R0','NATIVE'):changed})
    assert len(unique)==2 and not aliases


def test_shared_completion_preserves_draw_and_training_identity(monkeypatch):
    from src._internal.studies.graph.stage02 import s02_supplementary_screen as module
    p=make_panel({'a':[1.,2.,3.,4.,np.nan],'b':[2.,4.,3.,7.,1.]})
    r={'a':{'decision':'OBSERVED_LOG_APPROVED'}}
    cache=module.SharedCompletions()
    a=SupplementaryModel(p,r,cache)
    b=SupplementaryModel(replace(p,bundle=p.bundle.slice()),r,cache)
    calls=[]
    original=module.TypedImputer.fit
    def counted(self,train):
        calls.append(self.method)
        return original(self,train)
    monkeypatch.setattr(module.TypedImputer,'fit',counted)
    first=a.fit_imputer('I6',123).transform(a.panel.bundle,draw=0)
    second=b.fit_imputer('I6',123).transform(b.panel.bundle,draw=0)
    assert len(calls)==1 and cache.hits==1
    pd.testing.assert_frame_equal(first.values,second.values)
    pd.testing.assert_frame_equal(first.provenance,second.provenance)
    expected=SupplementaryModel(p,r).fit_imputer('I6',123).transform(p.bundle,draw=0)
    pd.testing.assert_frame_equal(first.values,expected.values)
    a.fit_imputer('I6',123).transform(a.panel.bundle,draw=1)
    a.fit_imputer('I6',124).transform(a.panel.bundle,draw=0)
    subset=a.training_subset(p.bundle.values.index[:4])
    assert subset.completion_cache is cache
    subset.fit_imputer('I6',123).transform(subset.panel.bundle,draw=0)
    altered=p.bundle.values.copy()
    altered.loc[0,'a']=9.
    other=SupplementaryModel(replace(p,bundle=replace(p.bundle,values=altered)),r,cache)
    other.fit_imputer('I6',123).transform(other.panel.bundle,draw=0)
    assert cache.misses==5
    assert cache.peak_entries==5
    cache.clear()
    assert not cache.entries and cache.hits==1
    with pytest.raises(ValueError,match='EXACT_TRAINING_BUNDLE'):
        a.fit_imputer('I6',123).transform(b.panel.bundle,draw=0)


def test_negative_i2_audit_does_not_modify_completion():
    from src._internal.studies.graph.stage02.s02_supplementary_screen import negative_log_audit
    p=make_panel({'a':[1.,2.,3.,4.,np.nan],'b':[2.,4.,3.,7.,1.]})
    m=SupplementaryModel(p,{'a':{'decision':'OBSERVED_LOG_APPROVED'}})
    result=m.fit_imputer('I0',123).transform(p.bundle)
    result.values.loc[4,'a']=-2.
    before=result.values.copy()
    audit=negative_log_audit(m,result)
    assert len(audit)==1 and audit[0]['source']=='a'
    assert audit[0]['n_negative_imputed']==1 and audit[0]['n_negative_observed']==0
    assert audit[0]['n_imputed']==1 and audit[0]['n_negative_total']==1
    pd.testing.assert_frame_equal(result.values,before)
