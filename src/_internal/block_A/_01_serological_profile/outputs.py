"""Publication of the analyte-level, wide and serology episode tables."""

from .schema import KEY


def write_episode_artifacts(args, selected_all, wide, clinical_spine):
    for path, frame, csv_copy in (
        (args.analyte_output, selected_all, True),
        (args.wide_output, wide, True),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        if csv_copy:
            frame.to_csv(path.with_suffix(".csv"), index=False)
    serology_cols = list(
        dict.fromkeys(
            KEY
            + [
                c
                for c in clinical_spine.columns
                if c in {"clinical_anchor_date", "clinical_visit_number"}
            ]
            + [
                c
                for c in wide
                if any(
                    x in c
                    for x in (
                        "anti_ro",
                        "anti_la",
                        "ana",
                        "rheumatoid_factor",
                        "cryoglobulin",
                        "complement_c4",
                        "baseline_",
                    )
                )
            ]
        )
    )
    wide[serology_cols].to_parquet(args.serology_output, index=False)
