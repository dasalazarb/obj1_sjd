"""Clinical characterization of Graph groups and embeddings."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.decomposition import PCA
import statsmodels.formula.api as smf
from src.studies._shared import benjamini_hochberg
from .features import _graph_source_column


POPS = ("Pop1", "Pop2", "Pop3")
OUTCOMES = ("sf36_pcs", "profad_total", "mdafs_global")
AGES = ("demo__age_at_baseline", "demo__age_at_visit", "ids__age_at_visit", "age_at_visit", "age")
SEXES = ("demo__sex", "ids__sex", "ids__gender", "sex", "gender")


def community_pop_crosswalk(membership: pd.DataFrame) -> pd.DataFrame:
    valid = (membership.mapper_covered & ~membership.community_membership_tie
             & membership.hard_community.notna() & membership.community_supported
             & membership.baseline_pop.isin(POPS))
    frame = membership.loc[valid, ["hard_community", "baseline_pop"]]
    columns = ["hard_community", "baseline_pop", "n_patients", "pct_within_community"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    table = frame.groupby(["hard_community", "baseline_pop"], observed=True).size().rename("n_patients").reset_index()
    table["pct_within_community"] = table.n_patients / table.groupby("hard_community").n_patients.transform("sum")
    return table[columns]


def community_characterization(baseline: pd.DataFrame, membership: pd.DataFrame,
                                 features: list[str], lab_names: dict[str, str],
                                 stability_status: dict[int, str] | None = None) -> pd.DataFrame:
    extras = [lab_names[key] for key in ("protein_total", "mcv", "bun", "lymphocyte_count") if key in lab_names]
    columns = list(dict.fromkeys(features + extras))
    eligible = (membership.mapper_covered & ~membership.community_membership_tie
                & membership.hard_community.notna() & membership.community_supported)
    data = membership.loc[eligible,
                          ["patient_id", "hard_community"]].dropna().merge(
        baseline[["patient_id", *columns]], on="patient_id", validate="one_to_one")
    rows = []
    for community, group in data.groupby("hard_community"):
        for feature in columns:
            values = pd.to_numeric(group[feature], errors="coerce").dropna().astype(float)
            rows.append({"hard_community": int(community),
                         "community_stability_status": (stability_status or {}).get(
                             int(community), "not_assessed"),
                         "feature": feature, "n": len(values),
                         "median": values.median(), "q1": values.quantile(.25),
                         "q3": values.quantile(.75), "mean": values.mean(), "sd": values.std()})
    return pd.DataFrame(rows, columns=["hard_community", "community_stability_status",
                                       "feature", "n", "median", "q1", "q3", "mean", "sd"])


def branch_characterization(baseline: pd.DataFrame, membership: pd.DataFrame,
                            features: list[str], lab_names: dict[str, str]) -> pd.DataFrame:
    """Compatibility helper for the historical connected-component output."""
    compatible = membership.rename(columns={"hard_branch": "hard_community"}).copy()
    compatible["community_supported"] = compatible["mapper_covered"]
    compatible["community_membership_tie"] = compatible.hard_community.isna()
    result = community_characterization(baseline, compatible, features, lab_names)
    return result.rename(columns={"hard_community": "hard_branch"})


def _baseline_covariate(baseline: pd.DataFrame, choices: tuple[str, ...]) -> str | None:
    return next((column for column in choices if column in baseline), None)


def fit_longitudinal_models(master: pd.DataFrame, baseline: pd.DataFrame,
                            membership: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    result_columns = ["outcome", "n_observations", "n_patients", "n_communities", "model",
                      "interaction_lr", "interaction_df", "interaction_p_value",
                      "interaction_q_value", "model_status", "error"]
    eligible_mask = (membership.mapper_covered & ~membership.community_membership_tie
                     & membership.hard_community.notna() & membership.community_supported)
    eligible = membership.loc[eligible_mask].copy()
    n_communities = eligible.hard_community.nunique()
    if n_communities < 2:
        rows = [{"outcome": outcome, "n_observations": 0, "n_patients": 0,
                 "n_communities": int(n_communities), "model": "", "interaction_lr": np.nan,
                 "interaction_df": np.nan, "interaction_p_value": np.nan,
                 "interaction_q_value": np.nan, "model_status": "not_estimable_single_community",
                 "error": ""}
                for outcome in OUTCOMES]
        return pd.DataFrame(rows, columns=result_columns), pd.DataFrame(), []
    assigned = eligible[['patient_id', 'hard_community']].merge(
        baseline[['patient_id','clinical_anchor_date']].rename(columns={'clinical_anchor_date':'index_date'}),
        on='patient_id', validate='one_to_one')
    long = master.merge(assigned, on='patient_id', how='inner', validate='many_to_one')
    long['time'] = (pd.to_datetime(long.clinical_anchor_date)-pd.to_datetime(long.index_date)).dt.days/365.25
    long = long.loc[long.time.gt(0)]
    if 'clinical_visit' in long:
        long = long.loc[long.clinical_visit.ne(False)]
    age, sex = _baseline_covariate(baseline, AGES), _baseline_covariate(baseline, SEXES)
    covars = ["patient_id"] + [x for x in (age, sex) if x]
    long = long.merge(baseline[covars].rename(columns={age: "baseline_age", sex: "baseline_sex"}), on="patient_id", how="left", validate="many_to_one")
    rows, plotted = [], []
    for outcome in OUTCOMES:
        source_column = _graph_source_column(long, outcome)
        if source_column is None:
            rows.append({"outcome": outcome, "n_observations": 0, "n_patients": 0, "n_communities": 0, "model": "", "interaction_lr": np.nan, "interaction_df": np.nan, "interaction_p_value": np.nan, "interaction_q_value": np.nan, "model_status": "outcome_not_available", "error": ""}); continue
        # Model/output labels remain stable; the integrated master is unchanged.
        long[outcome] = long[source_column]
        keep = ["patient_id", "hard_community", "time", outcome] + (["baseline_age"] if age else []) + (["baseline_sex"] if sex else [])
        data = long[keep].copy()
        data["time"] = pd.to_numeric(data["time"], errors="coerce")
        data[outcome] = pd.to_numeric(data[outcome], errors="coerce")
        if age: data["baseline_age"] = pd.to_numeric(data.baseline_age, errors="coerce")
        data = data.dropna(); number = data.hard_community.nunique()
        # Patsy cannot consume pandas' nullable Int64 extension dtype.
        data["hard_community"] = data["hard_community"].astype(int).astype("category")
        if sex:
            data["baseline_sex"] = data["baseline_sex"].astype(str).astype("category")
        adjustment = (["baseline_age"] if age else []) + (["C(baseline_sex)"] if sex else [])
        suffix = (" + " + " + ".join(adjustment)) if adjustment else ""
        rhs_full, rhs_reduced = "C(hard_community) * time" + suffix, "C(hard_community) + time" + suffix
        row = {"outcome": outcome, "n_observations": len(data), "n_patients": data.patient_id.nunique(), "n_communities": number,
               "model": f"{outcome} ~ {rhs_full}; random intercept patient", "interaction_lr": np.nan, "interaction_df": np.nan,
               "interaction_p_value": np.nan, "interaction_q_value": np.nan,
               "model_status": "insufficient_information", "error": ""}
        if len(data) >= 10 and data.patient_id.nunique() >= 3 and number >= 2 and data.time.nunique() >= 2:
            try:
                full = smf.mixedlm(f"Q('{outcome}') ~ {rhs_full}", data, groups=data.patient_id, re_formula="~1").fit(reml=False, method="lbfgs")
                reduced = smf.mixedlm(f"Q('{outcome}') ~ {rhs_reduced}", data, groups=data.patient_id, re_formula="~1").fit(reml=False, method="lbfgs")
                lr = max(0.0, 2 * (full.llf - reduced.llf)); dfree = number - 1
                row.update(interaction_lr=lr, interaction_df=dfree, interaction_p_value=float(chi2.sf(lr, dfree)), model_status="estimated")
                if len(plotted) < 3: plotted.append(outcome)
            except Exception as exc:
                row["model_status"] = "model_error"
                row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    results = pd.DataFrame(rows, columns=result_columns)
    results["interaction_q_value"] = benjamini_hochberg(results.interaction_p_value)
    return results, long, plotted


def pca_interpretation_tables(pca: PCA, features: list[str],
                              families: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create interpretable tables from the already fitted PCA (without refitting)."""
    loadings = pd.DataFrame({"feature": features,
                             "family": [families[feature] for feature in features]})
    top_rows = []
    for index, component in enumerate(pca.components_, 1):
        pc = f"PC{index}"
        loadings[f"{pc}_loading"] = component
        loadings[f"abs_{pc}_loading"] = np.abs(component)
        for direction, indices in (
                ("positive", np.argsort(component)[::-1][:10]),
                ("negative", np.argsort(component)[:10])):
            for rank, feature_index in enumerate(indices, 1):
                value = float(component[feature_index])
                top_rows.append({"PC": pc, "rank": rank,
                                 "feature": features[feature_index],
                                 "family": families[features[feature_index]],
                                 "loading": value, "abs_loading": abs(value),
                                 "direction": direction})
    ratios = pca.explained_variance_ratio_
    variance = pd.DataFrame({"PC": [f"PC{i}" for i in range(1, len(ratios) + 1)],
                             "explained_variance_ratio": ratios,
                             "cumulative_variance": np.cumsum(ratios)})
    return loadings, pd.DataFrame(top_rows), variance
