# Step 13 ESSDAI–POP explorer (local, optional)

Objective 2 / Block A: descriptive, retrospective exploration of the protected Step 13 v2 ESSDAI trajectories with visit-level POP states. This companion does not modify Steps 10–15 or their outputs, fit models, change the cohort or recompute classifications.

Run without arguments from the editor, or from the repository root:

```bash
python src/block_A/13_essdai_pop_explorer.py
```

Prerequisites: canonical Effective Step 10 and official Step 11 baseline, plus a successful Step 13 observed-pattern v2 release (`13_disease_activity_progression.py --observed-patterns-v2`). The explorer uses Step 15's existing manifest and structural validation; stale or missing artifacts stop execution. It consumes exact selected episode keys and published `pop__status`, not baseline POP, the nearest dated observation or a new classifier.

Output: `outputs/reports/block_A/13_essdai_pop_explorer/13_essdai_pop_explorer.html`. Open locally in a browser; no network or installation of browser-side dependencies. The summary and QC CSVs are in the corresponding `outputs/tables/block_A/13_essdai_pop_explorer/` and `outputs/qc/block_A/13_essdai_pop_explorer/` directories.

- Δ3 and Δ5 display their separate v2 assignments; the line itself always shows the same observed ESSDAI changes.
- Every point is colored by the POP recorded for that exact selected episode (canonical palette); null POP remains unclassifiable. Paths are gray because the state between observed dates is unknown.
- POP filtering uses any selected episode in the chosen population and retains the whole trajectory. POP-specific counts can overlap. Insufficient observations are counted separately. A time-window control changes the viewing range, not membership or eligibility.
- Hover over a path for the analytical ID and pattern, or a point for the exact selected episode, date, elapsed time, ESSDAI, ESSPRI and POP. Click to highlight and inspect the dates. Two-date paths are dashed.
- Read the report as a description of observed assessments only: not evidence of continuous activity, causal progression or prediction.

**Confidential:** the standalone HTML contains analytical identifiers, dates and measurements. All outputs are restricted, written with mode 0600, and already excluded by the repository's `outputs/` ignore rule. Do not commit, publish, email, or move outside authorized storage. Only checked-in source and synthetic tests may be shared. No new clinical inference or disclosure approval is implied.

Test: `python -m unittest discover -s tests -p test_13_essdai_pop_explorer.py`. These tests use synthetic in-memory data; canonical execution and clinical review are separate.
