"""Read-only artifact validation and atomic in-memory release snapshots."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Lock

import pandas as pd
import pyarrow.parquet as pq

from . import registry as reg

BASE = "11_integrated_baseline_characterization"
FOLLOW = "12_followup_characterization"
LAB = "01_serological_profile"
PATIENT = "patient_id"
EPISODE = "clinical_episode_id"
IDENTITY = [PATIENT, EPISODE, "clinical_baseline_episode_id", "clinical_anchor_date",
            "clinical_baseline_date", "clinical_visit", "is_clinical_baseline", "integration_version"]
AUDIT = [PATIENT, EPISODE, "clinical_anchor_date", "clinical_baseline_date",
         "included_in_primary_followup", "is_prebaseline"]
FILES = {
    "overall": ("tables_dir", "11_table1_overall.csv"),
    "by_pop": ("tables_dir", "11_table1_by_pop.csv"),
    "dictionary": ("tables_dir", "11_variable_dictionary.csv"),
    "availability": ("tables_dir", "11_baseline_variable_availability.csv"),
    "structural": ("qc_dir", "11_baseline_structural_qc.csv"),
    "variable_qc": ("qc_dir", "11_baseline_variable_qc.csv"),
    "followup_summary": ("followup_tables_dir", "12_followup_summary.csv"),
    "retention": ("followup_tables_dir", "12_retention.csv"),
    "metrics": ("followup_analytic_dir", "12_patient_followup_metrics.csv"),
    "gaps": ("followup_analytic_dir", "12_intervisit_gaps.csv"),
    "episode_audit": ("followup_qc_dir", "12_followup_episode_audit.csv"),
    "followup_qc": ("followup_qc_dir", "12_followup_qc.csv"),
    "visit_sequence": ("direct", "effective"),
    "lab_numeric": ("lab_tables_dir", "01_labs_longitudinal_summary_by_visit.csv"),
    "lab_category": ("lab_tables_dir", "01_labs_categorical_summary_by_visit.csv"),
    "lab_manifest": ("lab_tables_dir", "01_labs_longitudinal_figure_manifest.csv"),
    "lab_units_qc": ("lab_qc_dir", "01_labs_longitudinal_unit_comparability_qc.csv"),
    "lab_rows": ("direct", "lab_plot_data"),
    "baseline": ("direct", "baseline"),
    "provenance": ("direct", "provenance"),
    "approval": ("direct", "input_manifest"),
}
BASE_KEYS = ("baseline", "provenance", "overall", "by_pop", "dictionary", "availability")
FOLLOW_KEYS = ("metrics", "gaps", "followup_summary", "retention")
LAB_SOURCE_KEYS = ("lab_numeric", "lab_category", "lab_manifest", "lab_rows")
SAFE_NAME = re.compile(r"[a-z][a-z0-9_]{0,79}\Z")


class InvalidRelease(ValueError):
    """A fixed, display-safe source-validation error."""


def require(condition, message):
    if not condition:
        raise InvalidRelease(message)


def paths(args):
    return {key: getattr(args, name) if folder == "direct" else getattr(args, folder) / name
            for key, (folder, name) in FILES.items()}


def hash_file(path):
    if path is None or not path.is_file():
        return None
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprints(sources):
    return {key: hash_file(path) for key, path in sources.items()}


def csv(path, required=(), text=False):
    dtypes = str if text else {col: "string" for col in (PATIENT, EPISODE, "previous_clinical_episode_id", "category_full", "lab_id", "unit")}
    # Preserve category strings such as "NA" and zero-padded keys.
    frame = pd.read_csv(path, dtype=dtypes, keep_default_na=False, na_values=[""])
    require(set(required).issubset(frame), "An artifact is missing required columns.")
    return frame


def projected(path, required, optional=()):
    schema = set(pq.read_schema(path).names)
    require(set(required).issubset(schema), "A Parquet artifact is missing required columns.")
    cols = list(dict.fromkeys([*required, *(col for col in optional if col in schema)]))
    return pd.read_parquet(path, columns=cols)


def keys(frame, columns, unique=True):
    for column in columns:
        frame[column] = frame[column].astype("string")
        require(frame[column].notna().all() and frame[column].str.strip().ne("").all(),
                "A source contains a missing or blank linkage key.")
    require(not unique or not frame.duplicated(columns).any(), "A source contains duplicate linkage keys.")


def equal_table(actual, expected, columns, message):
    actual = actual[columns].fillna("").astype(str).reset_index(drop=True)
    expected = expected[columns].fillna("").astype(str).reset_index(drop=True)
    require(actual.equals(expected), message)


def load_baseline(p, hashes):
    for key in BASE_KEYS:
        require(hashes[key], f"Missing Step 11 artifact ({key}). Complete the normal Step 11 run or configure its paths.")
    flags = [flag for field in reg.FIELDS for flag in reg.validity_columns(field)]
    frame = projected(p["baseline"], IDENTITY[:2] + ["is_clinical_baseline", "pop_status"],
                      [*IDENTITY, *reg.FIELDS, *flags])
    keys(frame, [PATIENT])
    keys(frame, [PATIENT, EPISODE])
    require(frame.is_clinical_baseline.eq(True).fillna(False).all()
            and ("clinical_visit" not in frame or frame.clinical_visit.eq(True).fillna(False).all()),
            "The baseline includes rows outside the official clinical baseline.")
    if "clinical_baseline_episode_id" in frame:
        require(frame[EPISODE].eq(frame.clinical_baseline_episode_id.astype("string")).fillna(False).all(),
                "Baseline episode identity is inconsistent.")
    if {"clinical_anchor_date", "clinical_baseline_date"}.issubset(frame):
        anchor = pd.to_datetime(frame.clinical_anchor_date, errors="coerce")
        baseline_dates = pd.to_datetime(frame.clinical_baseline_date, errors="coerce")
        require((anchor.eq(baseline_dates) | (anchor.isna() & baseline_dates.isna())).all(),
                "Baseline anchor date is inconsistent.")
    provenance = json.loads(p["provenance"].read_text())
    require(provenance.get("n_patients") == len(frame)
            and provenance.get("baseline_definition") == "is_clinical_baseline == True",
            "Baseline count or definition disagrees with Step 11 provenance.")
    if "integration_version" in frame:
        require(sorted(frame.integration_version.dropna().astype(str).unique())
                == provenance.get("input_integration_version"), "Integration version disagrees with provenance.")
    overall_cols = ["Section", "Variable", "N available", "N missing", "Summary"]
    pop_cols = ["Section", "Variable", *reg.GROUPS]
    overall, by_pop = csv(p["overall"], overall_cols, text=True), csv(p["by_pop"], pop_cols, text=True)
    # Never serve labels from an unvalidated CSV, even if the patient count matches.
    expected = reg.baseline.build_table1(frame)
    equal_table(overall, expected[0], overall_cols, "Official Overall Table 1 disagrees with baseline.")
    equal_table(by_pop, expected[1], pop_cols, "Official Table 1 by Pop disagrees with baseline.")
    dictionary = csv(p["dictionary"], ["variable", "include_in_table1", "is_canonical"])
    require(not dictionary.variable.duplicated().any()
            and set(reg.FIELDS).intersection(frame) == set(dictionary.loc[
                dictionary.include_in_table1.astype(str).str.casefold().eq("true"), "variable"]),
            "The clinical dictionary disagrees with the Table 1 field catalog.")
    available = csv(p["availability"], ["variable", "n_baseline_total", "n_nonmissing", "n_valid"])
    require(not available.variable.duplicated().any(), "Availability has duplicate variables.")
    available = available.set_index("variable")
    for field in set(reg.FIELDS).intersection(frame):
        require(field in available.index and tuple(available.loc[field, ["n_baseline_total", "n_nonmissing", "n_valid"]])
                == (len(frame), frame[field].notna().sum(), reg.baseline.validity_mask(frame, field).sum()),
                "Published availability disagrees with baseline.")
    qc = []
    if hashes["structural"]:
        structural = csv(p["structural"], ["qc_check", "value", "status"])
        expected_checks = {
            "integrated_duplicate_patient_episode", "patients_without_baseline", "baseline_duplicate_patient",
            "baseline_episode_id_mismatch", "baseline_date_mismatch", "baseline_nonclinical",
        }
        require(structural.qc_check.is_unique and set(structural.qc_check) == expected_checks
                and structural.status.eq("pass").all() and structural.value.eq(0).all(),
                "Step 11 structural QC failed or is incomplete.")
        qc.append({"check": "Step 11 structural QC", "status": "pass", "count": len(structural)})
    else:
        qc.append({"check": "Step 11 structural QC", "status": "not available", "count": None})
    if hashes["variable_qc"]:
        warnings = csv(p["variable_qc"], ["variable", "qc_type", "n_violations", "status"])
        for row in warnings.loc[warnings.variable.isin(reg.FIELDS)].itertuples():
            if row.status == "warning" and row.qc_type in {"all missing", "zero variance", "range violation"}:
                qc.append({"check": row.qc_type, "field": row.variable, "status": "warning",
                           "count": int(row.n_violations)})
    release_meta = {"dictionary_fields": len(dictionary), "published_fields": len(set(reg.FIELDS).intersection(frame))}
    for name, pattern in [("run_date", r"\d{4}-\d{2}-\d{2}"), ("git_commit", r"[a-f0-9]{40}")]:
        value = provenance.get(name)
        if isinstance(value, str) and re.fullmatch(pattern, value):
            release_meta[name] = value
    return frame, overall[overall_cols], by_pop[pop_cols], release_meta, qc


def load_followup(p, hashes):
    if not all(hashes[key] for key in FOLLOW_KEYS):
        raise InvalidRelease("Complete Step 12 to enable follow-up metrics and retention.")
    columns = [PATIENT, *reg.FOLLOW_FIELDS, *reg.GAP_FIELDS, *reg.followup.RETENTION_COLUMNS.values()]
    metrics = csv(p["metrics"], columns)[columns]
    keys(metrics, [PATIENT])
    gaps = csv(p["gaps"], [PATIENT, EPISODE, "gap_days", "gap_negative"])[
        [PATIENT, EPISODE, "gap_days", "gap_negative"]]
    keys(gaps, [PATIENT, EPISODE])
    require(set(gaps[PATIENT]).issubset(metrics[PATIENT]), "Step 12 gaps contain unmatched patients.")
    counted = metrics.n_clinical_episodes
    dated = metrics.n_dated_clinical_episodes
    require((dated.ge(0) & counted.ge(dated) & counted.mod(1).eq(0) & dated.mod(1).eq(0)).all()
            and metrics.followup_days.dropna().ge(0).all()
            and gaps.gap_negative.isin([True, False]).all()
            and gaps.gap_days.lt(0).eq(gaps.gap_negative).all(), "Step 12 counts or dates are invalid.")
    gaps["gap_negative"] = gaps.gap_negative.astype(bool)
    eligible = gaps.loc[~gaps.gap_negative]
    intervals = eligible.groupby(PATIENT).gap_days
    expected_years = metrics.followup_days / 365.25
    expected_rate = (counted - 1).div(expected_years.where(expected_years.gt(0)))
    for field, expected in (("followup_years", expected_years), ("visits_per_followup_year", expected_rate),
                            ("median_gap_days", metrics[PATIENT].map(intervals.median())),
                            ("max_gap_days", metrics[PATIENT].map(intervals.max()))):
        actual = pd.to_numeric(metrics[field], errors="raise")
        require((actual.sub(expected).abs().le(expected.abs().mul(1e-10).add(1e-10))
                 | (actual.isna() & expected.isna())).all(), "Step 12 derived patient metrics disagree with source values.")
    if hashes["followup_qc"]:
        checks = csv(p["followup_qc"], ["qc_check", "value"])
        duplicate = checks.loc[checks.qc_check.eq("followup_duplicate_patient_episode_ids"), "value"]
        require(len(duplicate) == 1 and pd.to_numeric(duplicate, errors="coerce").eq(0).all(),
                "Step 12 episode keys failed structural QC.")
    for field, bound in zip(reg.GAP_FIELDS, (180, 365, 730)):
        require(metrics[field].isin([True, False]).all()
                and metrics[field].eq(metrics[PATIENT].isin(eligible.loc[eligible.gap_days.gt(bound), PATIENT])).all(),
                "Step 12 gap flag disagrees with eligible intervals.")
    for name, days in reg.followup.RETENTION_THRESHOLDS.items():
        field = reg.followup.RETENTION_COLUMNS[name]
        require(metrics[field].isin([True, False]).all()
                and metrics[field].eq(metrics.followup_days.ge(days)).all(),
                "Step 12 retention flags disagree with the producer thresholds.")
    official_retention = csv(p["retention"], ["cohort", "time", "days", "n_retained", "denominator", "pct_retained"])
    expected = reg.followup.build_retention_table({"Overall": metrics})
    equal_table(official_retention.loc[official_retention.cohort.eq("Overall")], expected,
                list(expected), "Official Step 12 retention disagrees with patient metrics.")
    official = csv(p["followup_summary"], ["Indicator", "Overall"], text=True)
    expected, _ = reg.followup.build_followup_summary(metrics, gaps)
    equal_table(official, expected, ["Indicator", "Overall"], "Official Step 12 summary disagrees with patient metrics.")
    return metrics, eligible, official[["Indicator", "Overall"]]


def load_timeline(p, hashes, metrics):
    if not hashes["episode_audit"] or not hashes["visit_sequence"]:
        raise InvalidRelease("The timeline requires the Step 12 episode audit and the effective episode spine.")
    audit = csv(p["episode_audit"], AUDIT)[AUDIT]
    keys(audit, [PATIENT, EPISODE])
    require(audit.included_in_primary_followup.isin([True, False]).all()
            and audit.is_prebaseline.isin([True, False]).all()
            and set(audit[PATIENT]).issubset(metrics[PATIENT]), "Invalid Step 12 episode audit.")
    spine_columns = [PATIENT, EPISODE, "clinical_visit_number", "clinical_visit",
                     "clinical_anchor_date", "clinical_baseline_date"]
    spine = projected(p["visit_sequence"], spine_columns)
    spine = spine.loc[spine.clinical_visit.eq(True).fillna(False)].drop(columns="clinical_visit").copy()
    keys(spine, [PATIENT, EPISODE])
    require(len(spine) == len(audit), "Episode spine and Step 12 audit have different cohorts.")
    merged = audit.merge(spine, on=[PATIENT, EPISODE], validate="one_to_one", suffixes=("", "_spine"))
    require(len(merged) == len(audit), "Episode spine and Step 12 audit keys disagree.")
    for field in ("clinical_anchor_date", "clinical_baseline_date"):
        merged[field] = pd.to_datetime(merged[field], errors="coerce")
        spine_dates = pd.to_datetime(merged[field + "_spine"], errors="coerce")
        require((merged[field].eq(spine_dates) | (merged[field].isna() & spine_dates.isna())).all(),
                "Episode spine and Step 12 audit dates disagree.")
    merged["elapsed_days"] = (merged.clinical_anchor_date - merged.clinical_baseline_date).dt.days
    require(merged.is_prebaseline.eq(merged.elapsed_days.lt(0)).all()
            and merged.included_in_primary_followup.eq(merged.elapsed_days.ge(0)).all(),
            "Step 12 episode flags disagree with its dates.")
    counted = merged.loc[~merged.is_prebaseline].groupby(PATIENT).size()
    eligible = merged.loc[merged.included_in_primary_followup]
    dated = eligible.groupby(PATIENT).size()
    last_day = metrics[PATIENT].map(eligible.groupby(PATIENT).elapsed_days.max())
    require(metrics[PATIENT].map(counted).fillna(0).eq(metrics.n_clinical_episodes).all()
            and metrics[PATIENT].map(dated).fillna(0).eq(metrics.n_dated_clinical_episodes).all()
            and (last_day.eq(metrics.followup_days) | (last_day.isna() & metrics.followup_days.isna())).all(),
            "Step 12 episode audit disagrees with countable episodes, dated episodes or last follow-up.")
    require(eligible.clinical_visit_number.dropna().ge(1).all()
            and eligible.clinical_visit_number.dropna().mod(1).eq(0).all()
            and not eligible.dropna(subset=["clinical_visit_number"]).duplicated([PATIENT, "clinical_visit_number"]).any(),
            "Eligible episode sequence is inconsistent.")
    return eligible[[PATIENT, "clinical_visit_number", "elapsed_days"]]


def load_labs(p, hashes):
    if not all(hashes[key] for key in LAB_SOURCE_KEYS):
        raise InvalidRelease("Generate the Step 01 longitudinal artifacts with --make-longitudinal-plots.")
    manifest = csv(p["lab_manifest"], ["lab_id"])
    require(manifest.lab_id.is_unique, "Step 01 figure manifest duplicates an analyte.")
    approved = {lab for lab in manifest.lab_id if isinstance(lab, str) and SAFE_NAME.fullmatch(lab)}
    rows = projected(p["lab_rows"], reg.LAB_ROWS)
    keys(rows, reg.LAB_KEYS)
    numeric = csv(p["lab_numeric"], reg.LAB_NUM)[reg.LAB_NUM]
    category = csv(p["lab_category"], reg.LAB_CAT)[reg.LAB_CAT]
    for name, frame in [("rows", rows), ("numeric", numeric), ("category", category)]:
        require(frame.lab_id.notna().all() and frame.lab_id.isin(approved).all()
                and frame.class_group.isin(reg.labs.GROUPS).all()
                and frame.clinical_visit_number.ge(1).all() and frame.clinical_visit_number.mod(1).eq(0).all(),
                f"Step 01 {name} has unregistered analytes, groups or clinical visit numbers.")
    require(rows.groupby(PATIENT).class_group.nunique().le(1).all()
            and not rows.duplicated([PATIENT, "lab_id", "clinical_visit_number"]).any(),
            "Step 01 class history or visit grain is inconsistent.")
    require(rows.value_status.isin({"valid_numeric", "documented_nonnumeric", "not_measured", "censored_numeric",
                                    "noncomparable_or_conflict", "excluded_raw_nonresult"}).all(),
            "Step 01 plotting data has an unrecognized result status.")
    numeric_keys = reg.LAB_NUM[:3]
    categorical_keys = reg.LAB_CAT[:4]
    require(not numeric.duplicated(numeric_keys).any() and not category.duplicated(categorical_keys).any(),
            "Step 01 summary cells are duplicated.")
    expected_cat = reg.labs.summarize_categorical_by_group_visit(rows)
    equal_table(category.sort_values(categorical_keys), expected_cat.sort_values(categorical_keys),
                reg.LAB_CAT, "Official Step 01 categorical counts disagree with plotting data.")
    # A one-replicate computation verifies the deterministic statistics. Official
    # bootstrap intervals are read directly because the original run settings may differ.
    expected = reg.labs.summarize_observed_by_group_visit(rows, reps=1)
    cols = [f for f in reg.LAB_NUM if f not in {"ci95_low", "ci95_high"}]
    fields = ["mean", "median", "sd", "q25", "q75"]
    a = numeric.sort_values(numeric_keys).reset_index(drop=True)
    b = expected.sort_values(numeric_keys).reset_index(drop=True)
    equal_table(a, b, [f for f in cols if f not in fields],
                "Official Step 01 numeric counts or metadata disagree with plotting data.")
    require(all(a[f].sub(b[f]).abs().le(b[f].abs().mul(1e-10).add(1e-10)).where(
        a[f].notna() | b[f].notna(), True).all() for f in fields),
        "Official Step 01 numeric estimates disagree with plotting data.")
    require(a.ci95_low.isna().eq(a.ci95_high.isna()).all()
            and (a.ci95_low.isna() | (a.n_patients_numeric.ge(2) & a.ci95_low.le(a.ci95_high))).all(),
            "Step 01 numeric confidence intervals are inconsistent.")
    valid = rows.loc[rows.value_status.eq("valid_numeric")]
    require(pd.to_numeric(valid.plot_value, errors="coerce").abs().lt(float("inf")).all(),
            "Step 01 contains nonfinite values marked as valid numeric.")
    mixed = set(valid.groupby("lab_id").plot_unit.nunique().loc[lambda n: n > 1].index)
    mixed.update(valid.loc[valid.plot_unit.isna() | valid.plot_unit.eq(""), "lab_id"])
    return rows, numeric, category, mixed


@dataclass(frozen=True)
class Release:
    id: str
    frame: pd.DataFrame
    overall: pd.DataFrame
    by_pop: pd.DataFrame
    metadata: dict
    qc: list
    follow: tuple | None
    timeline: pd.DataFrame | None
    lab: tuple | None
    availability: dict
    linked: frozenset
    hashes: dict
    source_version: str | None
    linkage: str


def verify_approval(path, hashes, follow, timeline, lab):
    if not hashes["approval"]:
        return frozenset(), None
    approval = json.loads(path.read_text())
    require(approval.get("schema") == 1
            and approval.get("key_namespace") == "canonical-patient-id"
            and isinstance(approval.get("source_version"), str)
            and re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", approval["source_version"]),
            "Invalid reviewed input manifest.")
    modules = approval.get("linked_modules", [])
    require(isinstance(modules, list) and set(modules).issubset({"followup", "lab"}),
            "The input manifest names an unsupported module.")
    required = set(BASE_KEYS)
    if "followup" in modules:
        require(follow is not None, "The reviewed follow-up release is unavailable.")
        required.update(FOLLOW_KEYS)
        if timeline is not None:
            required.update(("visit_sequence", "episode_audit"))
    if "lab" in modules:
        require(lab is not None, "The reviewed laboratory release is unavailable.")
        required.update(LAB_SOURCE_KEYS)
    recorded = approval.get("sha256", {})
    require(all(hashes[key] and hashes[key] == recorded.get(key) for key in required),
            "The reviewed input manifest does not match the current artifact hashes.")
    return frozenset(modules), approval["source_version"]


def load(sources):
    try:
        hashes = fingerprints(sources)
        frame, overall, by_pop, metadata, qc = load_baseline(sources, hashes)
    except InvalidRelease:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        raise InvalidRelease("Step 11 artifacts could not be read or validated.") from None
    optional = {}
    statuses = {}

    def read_optional(name, loader, *args):
        try:
            optional[name] = loader(sources, hashes, *args)
            statuses[name] = "ready"
        except InvalidRelease as exc:
            optional[name], statuses[name] = None, str(exc)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            optional[name], statuses[name] = None, f"The {name} artifacts could not be read or validated."

    read_optional("followup", load_followup)
    if optional["followup"]:
        read_optional("timeline", load_timeline, optional["followup"][0])
    else:
        statuses["timeline"] = statuses["followup"]
    read_optional("lab", load_labs)
    linkage = "Independent native cohorts. Cross-module filters require a reviewed input manifest."
    try:
        linked, version = verify_approval(sources["approval"], hashes, optional["followup"],
                                          optional.get("timeline"), optional["lab"])
        if linked:
            linkage = "Linked sources verified against the reviewed manifest."
    except InvalidRelease as exc:
        linked, version, linkage = frozenset(), None, str(exc)
    except (OSError, ValueError, TypeError, AttributeError):
        linked, version, linkage = frozenset(), None, "The reviewed input manifest could not be validated."
    try:
        require(hashes == fingerprints(sources), "Source files changed during validation. Refresh after publication completes.")
    except OSError:
        raise InvalidRelease("Source snapshots could not be verified.") from None
    digest = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return Release(digest, frame, overall, by_pop, metadata, qc, optional["followup"],
                   optional.get("timeline"), optional["lab"], statuses, linked, hashes, version, linkage)


class Catalog:
    def __init__(self, sources):
        self.sources = sources
        self.lock = Lock()
        self.refresh_lock = Lock()
        self.release = None
        self.state = "blocked"
        self.message = "Awaiting artifact validation."
        self.refresh()

    def refresh(self):
        with self.refresh_lock:
            try:
                candidate = load(self.sources)
                with self.lock:
                    if self.release:
                        if not self.release.linked.issubset(candidate.linked):
                            raise InvalidRelease(candidate.linkage)
                        for name, status in self.release.availability.items():
                            if status == "ready" and candidate.availability[name] != "ready":
                                raise InvalidRelease(f"The previously validated {name} module did not refresh.")
                    self.release, self.state, self.message = candidate, "ready", "Artifacts validated."
            except InvalidRelease as exc:
                with self.lock:
                    self.state = "stale" if self.release else "blocked"
                    self.message = str(exc)
            return self.snapshot()

    def snapshot(self):
        with self.lock:
            return self.release, self.state, self.message
