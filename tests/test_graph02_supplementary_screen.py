import numpy as np
import pandas as pd
import pytest
from dataclasses import replace
from tests.test_graph02_observed_scaling import make_panel
from src.studies.graph.stage02.s02_supplementary_screen import SupplementaryModel, applicability, family_group_matrix, frozen_native
from src.studies.graph.stage02.s02_reconstruction_data import NotEstimable
from src.studies.graph.stage02.s02_reconstruction_run import ReconstructionStudy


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
