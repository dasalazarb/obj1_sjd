"""Descriptive clinical organization of frozen Mapper patient relationships."""
import numpy as np
import pandas as pd

FILE = '03_graph_clinical_relevance.csv'
COLUMNS = ['scenario_id','experiment_family','representation','panel','imputation','draw',
           'source_column','domain','unit','view','role','tier','statistic','level',
           'n_covered','n_observed','n_linked_patients','n_linked_pairs','n_unlinked_pairs',
           'linked_difference','unlinked_difference','relative_similarity','status','reason']


def pair_summary(values, structural, linked, covered, minimum, categorical=False):
    """Unique unordered pairs; overlapping nodes never duplicate pairs.

    Compare co-members with non-co-members in the same observed covered
    population. Positive relative_similarity means smaller linked distance.
    This is descriptive, not an independent-pair test or causal adjustment.
    """
    valid = covered & ~structural & np.isfinite(values)
    i,j = np.triu_indices(len(values),1)
    keep = valid[i] & valid[j]
    i,j = i[keep],j[keep]
    same = linked[i,j]
    n = int(valid.sum())
    n_linked = len(set(i[same]) | set(j[same]))
    n_unlinked = len(set(i[~same]) | set(j[~same]))
    result = dict(n_covered=int(covered.sum()),n_observed=n,
                  n_linked_patients=n_linked,n_linked_pairs=int(same.sum()),
                  n_unlinked_pairs=int((~same).sum()),linked_difference=None,
                  unlinked_difference=None,relative_similarity=None,
                  status='NOT_ESTIMABLE',reason='INSUFFICIENT_PAIR_SUPPORT')
    if min(n,n_linked,n_unlinked)<minimum or not same.any() or same.all():
        return result
    if categorical:
        count = int(values[valid].sum())
        if min(count,n-count)<minimum:
            result['reason']='SMALL_CATEGORY_OR_COMPLEMENT'
            return result
    distances = np.abs(values[i]-values[j])
    a,b = float(distances[same].mean()),float(distances[~same].mean())
    if a+b==0:
        result['reason']='NO_CLINICAL_VARIATION'
        return result
    result.update(linked_difference=a,unlinked_difference=b,
                  relative_similarity=(b-a)/(a+b),status='DESCRIPTIVE',reason='')
    return result


def evaluate(directory, detailed, groups, roles, views, patient_ids, minimum):
    index={p:i for i,p in enumerate(patient_ids)}
    rows=[]
    for scenario in detailed.to_dict('records'):
        sid=scenario['scenario_id']
        linked=np.zeros((len(index),len(index)),dtype=bool)
        covered=np.zeros(len(index),dtype=bool)
        for members in groups[sid].values():
            ids=[index[p] for p in members if p in index]
            covered[ids]=True
            linked[np.ix_(ids,ids)]=True
        for context,level,statistic,values,structural in views:
            view,source,domain,unit=context
            if view!='snapshot':
                continue
            role=roles[sid][source]
            result=pair_summary(values,structural,linked,covered,minimum,
                                categorical=statistic=='proportion')
            rows.append(dict(
                **{k:scenario[k] for k in ('scenario_id','experiment_family','representation','panel','imputation','draw')},
                source_column=source,domain=domain,unit=unit,view=view,role=role['role'],
                tier=role['tier'],statistic=statistic,level=level,**result))
    result=pd.DataFrame(rows,columns=COLUMNS)
    result.to_csv(directory/FILE,index=False)
    (directory/FILE).chmod(0o600)
    return result
