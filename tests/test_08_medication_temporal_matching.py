import pandas as pd
import pytest
from src._internal.block_A._08_build_medications.dates import parse_date, exact_day
from src._internal.block_A._08_build_medications.episode_linkage import match
from src._internal.block_A._08_build_medications.documentation import pseudonym

@pytest.mark.parametrize('value',['2020-02-29','2020-02-29 12:30','2020-02-29T12:30:01.123Z',
    '02/29/2020','02/29/2020 12:30','02/29/2020 12:30:01.125 PM +00:00'])
def test_source_dates_retain_recorded_day(value):
    assert exact_day(value)==pd.Timestamp('2020-02-29')

@pytest.mark.parametrize('value',['2020','2020-02','02/2020','02/30/2020',r'\\d{4}-\\d{2}-\\d{2}','2020-01-01 junk'])
def test_partial_invalid_and_double_escaped_dates_cannot_match(value):
    assert pd.isna(exact_day(value))


def test_leap_year_boundaries_priority_and_patient_isolation():
    secret=b'x'*32
    spine=pd.DataFrame({'patient_id':['A','B'],'clinical_episode_id':['a','b'],
        'clinical_anchor_date':['2020-02-29']*2,'episode_start_date':['2020-02-29']*2,
        'episode_end_date':['2020-02-29']*2,'clinical_visit':[True]*2})
    docs=[]
    for i,date in enumerate(['2019-02-28','2021-02-28','2019-02-27','2021-03-01']):
        docs.append(dict(documentation_record_id=str(i),linked_patient_pseudonymous=pseudonym(secret,'patient','A'),
            source_kind='BTRIS',medication_name='synthetic drug',canonical_medication_name='synthetic drug',
            name_requires_review=False,order_start_raw=date,
            order_end_raw='',initial_consent_raw='',qc_flags=''))
    links=match(pd.DataFrame(docs),spine,secret)
    assert links.documentation_record_id.tolist()==['0','1']
    assert links.patient_id.eq('A').all()
    assert links.relation_to_episode.tolist()==['before_episode','after_episode']
    assert links.post_anchor.tolist()==[False,True]


def test_partial_date_preserves_uncertainty():
    result=parse_date('2020-02')
    assert result['precision']=='month' and result['parsed']==''
    assert result['lower_bound']=='2020-02-01' and result['upper_bound']=='2020-02-29'


def test_reference_priority_is_episode_specific_and_dates_parsed_once(monkeypatch):
    from src._internal.block_A._08_build_medications import episode_linkage
    secret = b'x' * 32
    spine = pd.DataFrame({
        'patient_id': ['A', 'A'], 'clinical_episode_id': ['a', 'b'],
        'clinical_anchor_date': ['2020-02-29', '2022-02-28'],
        'episode_start_date': ['2020-02-29', '2022-02-28'],
        'episode_end_date': ['2020-02-29', '2022-02-28'], 'clinical_visit': [True, True]})
    document = dict(documentation_record_id='1',
        linked_patient_pseudonymous=pseudonym(secret, 'patient', 'A'),
        source_kind='BTRIS', medication_name='synthetic drug',
        canonical_medication_name='synthetic drug', name_requires_review=False,
        order_start_raw='2020-02-29', order_end_raw='2022-02-28',
        initial_consent_raw='2021-02-28', qc_flags='')
    calls = []
    original = episode_linkage.exact_day
    def count(value):
        calls.append(value)
        return original(value)
    monkeypatch.setattr(episode_linkage, 'exact_day', count)
    links = episode_linkage.match(pd.DataFrame([document]), spine, secret)
    assert links.selected_reference_kind.tolist() == ['order_start', 'order_end']
    assert links.matching_reference_kinds.tolist() == ['order_start|initial_consent', 'order_end|initial_consent']
    assert len(calls) == 3 * len(spine) + 3
