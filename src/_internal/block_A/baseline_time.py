"""Validate signed time relative to the authoritative eligible clinical baseline."""
import numpy as np
import pandas as pd


def validate_signed_baseline_time(frame):
    """Accept real pre-baseline episodes; reject inconsistent dates or signed time.

    Patients without a baseline retain missing elapsed time. Never change input.
    """
    anchor = pd.to_datetime(frame["clinical_anchor_date"], errors="coerce")
    baseline = pd.to_datetime(frame["clinical_baseline_date"], errors="coerce")
    expected = (anchor - baseline).dt.days
    days = pd.to_numeric(frame["time_since_clinical_baseline_days"], errors="coerce")
    years = pd.to_numeric(frame["time_since_clinical_baseline_years"], errors="coerce")
    e = expected.to_numpy(dtype=float, na_value=np.nan)
    d = days.to_numpy(dtype=float, na_value=np.nan)
    y = years.to_numpy(dtype=float, na_value=np.nan)
    if not np.allclose(d, e, rtol=0, atol=0, equal_nan=True):
        raise ValueError("Elapsed days conflict with canonical baseline dates")
    if not np.allclose(y, e/365.25, rtol=0, atol=1e-8, equal_nan=True):
        raise ValueError("Elapsed years conflict with canonical baseline dates")
    base = frame["is_clinical_baseline"].eq(True).fillna(False)
    if not days.loc[base].eq(0).fillna(False).all():
        raise ValueError("Official baseline must have zero elapsed time")
    negative = days.lt(0).fillna(False)
    return int(negative.sum())
