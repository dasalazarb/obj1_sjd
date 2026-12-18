# Results registry — operating contract

The public RESULTS_SUMMARY.csv is intentionally header-only until institutional disclosure approval. The restricted registry is generated locally, outside Git, by src/research_context/build_results_summary.py (Python >=3.9, standard library). It never grants disclosure approval or uploads results.

## First pass: evidence inventory

Use the exact producer directories and filenames in [Block A story map](../block_A/story_map.md) and REV-01–04 in [DECISIONS](DECISIONS.md). Match every source to the corrected Effective release, run manifest, producer commit and configuration. Do not infer a release from file modification time. Existing valid runs are reused.

| Manuscript section | Producer / initial aggregate sources |
|---|---|
| 3.1 | Step 01 POP counts; Step 11 Table 1 and availability; Step 12 follow-up |
| 3.2 | Step 13 ESSDAI longitudinal model, sensitivity and clinical change summaries |
| 3.3 | Step 10 consecutive transition matrix, rates, intensities and sojourn |
| 3.4 | Step 13 aggregate time-to-event and domain support; Step 06 incident domains; Pharma first-arrival outputs where applicable |
| 3.5 | Step 13 v2 pattern summary, eligibility and follow-up sensitivity; route/domain integration once available |
| 3.6 | Step 14 inclusive v2 models and sensitivities; relevant Pharma aggregate models |
| Supplement | Steps 07–09 and 15–17 where relevant and supported |
| Economics | Separate review extraction and compatible cohort correlations; mappings pending protocol and source schemas |

## Local usage

Create a JSON specification in authorized storage, using exact CSV headers inspected locally. Example below is synthetic, not a mapping verified against a clinical producer.

```json
{
  "sources": [{
    "path": "synthetic.csv",
    "sha256": "REPLACE_WITH_SHA256",
    "aggregate_only": true,
    "constants": {
      "experiment_id": "TEST",
      "run_id": "synthetic",
      "dataset_version": "synthetic",
      "scenario": "reference",
      "metric_name": "mean_slope",
      "metric_unit": "points/year",
      "status": "estimated",
      "evidence_reference": "synthetic",
      "git_commit": "test",
      "estimand": "mean slope",
      "time_origin": "index",
      "review_status": "unreviewed"
    },
    "columns": {"metric_value": "value", "n_patients": "n"}
  }]
}
```

```bash
sha256sum "$AUTHORIZED_ROOT/synthetic.csv"
python src/research_context/build_results_summary.py \
  --root "$AUTHORIZED_ROOT" \
  --spec "$AUTHORIZED_ROOT/mapping.json" \
  --output "$AUTHORIZED_ROOT/registry/results_v001.csv"
```

Root must be authorized storage outside the repository for output; sources must be inside root (stage authorized aggregate copies if needed). The operator must verify that source tables are aggregate-only and mappings contain no identifiers. The declaration is not an automated privacy audit. Optional where filters use exact string equality. Multiple mappings can extract different metrics from the same table. Missing fields stay blank, never zero. Non-estimable/failed/blocked rows must have blank metric_value. Explicit mapping avoids guessing column semantics. The exporter rejects checksum mismatch, unknown columns, duplicate identities and invalid numeric values; it refuses overwrites and labels all output restricted. It does not certify manifest lineage, confidence interval validity, clinical review or disclosure. Keep specifications, source hashes and output versions in authorized storage.

Extended local fields: manuscript_section, estimand, time_origin, stratum, ci_lower, ci_upper, confidence_level (fraction), p_value, q_value, source_sha256, source_row (CSV record ordinal including header), review_status. Encode model/comparator/threshold in scenario or estimand and group in stratum; distinguish patient, episode, interval and person-time denominators. Preserve historic runs separately. Review status and dataset version are operator-supplied, not inferred.

## Next action

Inspect actual aggregate headers and manifests on Biowulf; create verified producer-specific mappings for 3.1–3.6, then run locally. No clinical mappings or metrics have been verified yet. Export to public registry only through separate institutional disclosure review of exact rows and metadata; no automatic public export is implemented.
