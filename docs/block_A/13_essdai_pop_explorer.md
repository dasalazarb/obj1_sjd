# Step 13 ESSDAI / ESSPRI–POP explorer (local, optional)

Objective 2 / Block A: descriptive, retrospective exploration of the protected Step 13 v2 ESSDAI trajectories and an independent, exploratory ESSPRI view, both with visit-level POP states. This companion does not modify Steps 10–15 or their outputs, fit models, change the cohort or recompute existing ESSDAI/POP classifications.

Run without arguments from the editor, or from the repository root:

```bash
python src/block_A/13_essdai_pop_explorer.py
```

Prerequisites: canonical Effective Step 10 and official Step 11 baseline, plus a successful Step 13 observed-pattern v2 release (`13_disease_activity_progression.py --observed-patterns-v2`). The explorer uses Step 15's existing manifest and structural validation; stale or missing artifacts stop execution. Both views use exact episode keys and published `pop__status`, not baseline POP, nearest dated observations or new POP classifications.

Output: `outputs/reports/block_A/13_essdai_pop_explorer/13_essdai_pop_explorer.html`. Open locally in a browser; no network or installation of browser-side dependencies. The separate ESSDAI (unchanged schema) and ESSPRI summaries and shared QC CSV are in the corresponding `outputs/tables/block_A/13_essdai_pop_explorer/` and `outputs/qc/block_A/13_essdai_pop_explorer/` directories.

- The ESSDAI / ESSPRI selector changes the measure, measure-specific eligible cohort, index, pattern counts, plots and visit details, within one HTML.
- For ESSDAI, Δ3 and Δ5 display the separate protected v2 assignments; the same observed ESSDAI changes are displayed. For ESSPRI, Δ3 and Δ5 use separate exploratory observed-pattern assignments; the same observed ESSPRI changes are displayed. The cutoffs are absolute point changes from the selected measure-specific index, not adjacent changes.
- Every point is colored by the POP recorded for that exact selected episode (canonical palette); null POP remains unclassifiable. Paths are gray because the state between observed dates is unknown.
- POP filtering uses any selected episode in the chosen population and retains the whole trajectory. POP-specific counts can overlap. Insufficient observations are counted separately. Scroll over a chart to zoom, drag in Pan mode to move the axes after zooming, or drag a rectangle in Box zoom mode. The Axes selector restricts navigation to X, Y or both; +/− zoom in/out, and Reset axes restores the full range. All four panels use synchronized axes; navigation changes neither membership nor eligibility.
- Hover over a path for the analytical ID and pattern, or a point for the exact selected episode, date, elapsed time, ESSDAI, ESSPRI and POP. Click to highlight and inspect the dates. Two-date paths are dashed.
- Read the report as a description of observed assessments only: not evidence of continuous activity, causal progression or prediction.

## ESSPRI exploratory grouping

Use the published complete `esspri__total` (0–10) in the same canonical Effective cohort, **independently** of ESSDAI availability and ESSDAI pattern eligibility. Require at least two distinct dates on or after official baseline. The official baseline episode takes precedence when ESSPRI is available; if missing, use first strictly later valid ESSPRI. Other baseline-date episodes and pre-baseline observations do not replace the official baseline. On later same-date episodes select the last canonical episode ID among valid ESSPRI measurements, matching the Step 13 v2 primary selection policy; discordant follow-up dates are counted in QC. Null ESSPRI is not imputed; an invalid non-null score stops execution. Missing ESSDAI does not exclude an ESSPRI observation; hover displays Missing and the published POP is retained.

For threshold k = 3 or 5, relative to the patient-specific ESSPRI index, use the same inclusive excursion/reversion logic as ESSDAI v2:

- Within threshold: no observed change reaches +k or −k.
- Worsening: at least one observed change ≥ +k, without subsequent observed return below +k.
- Improvement: at least one observed change ≤ −k, without subsequent observed return above −k.
- Intermittent: at least three dates, with both excursions or an observed reversion of an excursion. Two dates can indicate direction only.

Differences are rounded only at numerical precision (10 decimal places) to avoid floating-point threshold artifacts. These ESSPRI thresholds are requested exploratory cutoffs, **not validated clinical response thresholds**; ESSPRI spans only 0–10 and crossing opportunity depends on the index score (floor/ceiling). The existing clinical improvement definitions in config.py are unchanged. Denominators and follow-up dates may differ between ESSDAI and ESSPRI; POP groups can overlap and POP is partly determined by ESSPRI, so the relationship is descriptive, not independent validation. No new clinical decision or upstream/downstream contract is introduced. The ESSPRI summary is `13_esspri_pop_summary.csv` within the existing explorer tables directory.

**Confidential:** the standalone HTML contains analytical identifiers, dates and measurements. All outputs are restricted, written with mode 0600, and already excluded by the repository's `outputs/` ignore rule. Do not commit, publish, email, or move outside authorized storage. Only checked-in source and synthetic tests may be shared. No new clinical inference or disclosure approval is implied.

Tests: `python -m unittest discover -s tests -p test_13_essdai_pop_explorer.py` and optionally `node tests/test_13_essdai_pop_explorer_navigation.js`. These test synthetic data and navigation handlers with a minimal DOM stub; actual browser rendering, canonical execution and clinical review are separate.

