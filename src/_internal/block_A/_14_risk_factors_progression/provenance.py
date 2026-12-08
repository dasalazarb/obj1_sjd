"""Code fingerprints and analysis manifests."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import pandas as pd
from common import PROJECT_ROOT as ROOT
from .contracts import (
    ADJUSTMENT_LEVELS,
    ADJUSTMENT_RULE_VERSION,
    ADJUSTMENT_SELECTION_RULE,
    COMPOSITION_AUDIT_RULE_VERSION,
    COMPOSITION_RULE_VERSION,
    DURATION_RULE_VERSION,
    EVENT_NOTE,
    EVENTS_PER_PARAMETER,
    FDR_RULE_VERSION,
    HYPOTHESIS_RULE_VERSION,
    LEAVE_SOURCE_SENSITIVITY,
    MIN_CROSS_EXPOSED_EVENTS,
    MIN_EXPOSED,
    MIN_EXPOSED_EVENTS,
    MIN_INTERVALS,
    MIN_PATIENTS_MODEL,
    MIN_REPEATED_PATIENTS,
    MIN_UNEXPOSED,
    RANDOM_SEED,
    TV_NOTE,
)


def _write_csv(frame, path):
    if len(frame.columns) == 0:
        frame = pd.DataFrame(columns=["model_status", "support_reason"])
    frame.to_csv(path, index=False)


FINGERPRINT_EXCLUDED = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".ipynb_checkpoints", "data", "outputs", "work", "dist", "build", "site-packages",
    "node_modules", "vendor", ".tox", ".nox", ".cache"}
CODE_SUFFIXES = {".py", ".yml", ".yaml", ".json", ".toml", ".ini", ".cfg", ".js", ".ts", ".tsx", ".css", ".html", ".sh", ".ipynb", ".r"}


def scientific_code_path(path):
    parts = Path(path).parts
    if any(part in FINGERPRINT_EXCLUDED or part.startswith((".venv_", ".venv-", "venv_", "env_")) for part in parts):
        return False
    return Path(path).suffix.lower() in CODE_SUFFIXES or Path(path).name.startswith("requirements")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_code_fingerprint(root=ROOT):
    """Prune environments before traversal; hash scientific code/config only."""
    root = Path(root)
    files = {}
    for directory, subdirs, names in os.walk(root, followlinks=False):
        subdirs[:] = sorted(d for d in subdirs if d not in FINGERPRINT_EXCLUDED and
                           not d.startswith((".venv_", ".venv-", "venv_", "env_")) and not (Path(directory)/d).is_symlink())
        for name in sorted(names):
            path = Path(directory)/name
            relative = path.relative_to(root).as_posix()
            if scientific_code_path(relative) and not path.is_symlink():
                files[relative] = sha256_file(path)
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    commit, branch, status = git("rev-parse", "HEAD"), git("branch", "--show-current"), git("status", "--porcelain=v1", "-z", "--untracked-files=all")
    changed, untracked = [], []
    records = iter(status.stdout.split("\0"))
    for record in records:
        if not record:
            continue
        flag, path = record[:2], record[3:]
        paths = [path]
        if "R" in flag or "C" in flag:
            paths.append(next(records, ""))
        for relative in paths:
            if scientific_code_path(relative):
                changed.append(relative)
                if flag == "??":
                    untracked.append(relative)
    diff = git("diff", "HEAD", "--", *sorted(set(changed))) if changed else None
    identified = commit.returncode == status.returncode == 0
    dirty_code = bool(changed)
    dirty_worktree = bool(status.stdout)
    return {"git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "git_branch": branch.stdout.strip() if branch.returncode == 0 else None,
        "git_worktree_dirty": dirty_worktree, "git_code_dirty": dirty_code,
        "untracked_scientific_code": sorted(set(untracked)), "changed_scientific_code": sorted(set(changed)),
        "git_diff_sha256": hashlib.sha256((diff.stdout if diff else "").encode()).hexdigest(),
        "code_file_sha256": files,
        "code_tree_sha256": hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "reproducibility_status": "unknown_git_state" if not identified else "dirty_untracked_code" if untracked else
            "dirty_tracked_code" if dirty_code else "code_identified_noncode_changes" if dirty_worktree else "fully_reproducible",
        "fingerprint_exclusions": sorted(FINGERPRINT_EXCLUDED) + [".venv_*", ".venv-*", "venv_*", "env_*"]}


def write_closure_summary(metadata, dirs, results=None, pending=None):
    pending = list(pending or [])
    if metadata.get("dry_run"):
        pending.append("Dry run: inferential models have not been fitted.")
    if metadata.get("git_code_dirty") or metadata.get("reproducibility_status") == "unknown_git_state":
        pending.append("Final run must use an identified committed scientific code state.")
    if metadata.get("input_origin") != "canonical":
        pending.append("Synthetic validation cannot close the real cohort; rerun using canonical inputs.")
    status = "CONDITIONAL" if pending else "PASS"
    metadata["closure_status"] = {"leave_source_domain_outcome": "implemented; support and inference in sensitivity/QC outputs",
        "treatment_adjustment_decision": metadata.get("treatment_adjustment", {}).get("status", "not_audited"),
        "composition_discordance_audit": "source/provenance inconsistency retained; complete concordance required; no upstream fix inferred",
        "reproducibility": metadata.get("reproducibility_status"), "final_decision": status, "pending": pending}
    metrics = metadata.get("primary_snapshot", {})
    lines = ["# Step 14 closure summary", "", f"Commit SHA: `{metadata.get('git_commit')}`",
        f"Input SHA-256: `{json.dumps(metadata.get('input_sha256', {}), sort_keys=True)}`",
        f"Cohort: {metadata.get('n_baseline_patients')} baseline patients; {metadata.get('n_episodes')} episodes.",
        f"Structural QC: {metadata.get('structural_qc_status', 'not_run')}. Temporal leakage: {metadata.get('temporal_leakage_status', 'not_run')}.",
        "Adjustment: prespecified Full > Reduced A > Reduced B > Minimal; no post-fit covariate reselection.",
        f"Disease duration: {metadata.get('disease_duration_decision')}",
        f"Treatment: {metadata.get('treatment_adjustment')}",
        f"Composition (unique FROM episodes): {metadata.get('composition_snapshot')}",
        "Composition policy: recorded total and all domains preserved; provenance inconsistency excluded from sensitivities.",
        "Leave-source policy: subtract source contribution at TO and FROM; shared matched intervals and fixed adjustment level; no primary BH.",
        f"Primary inference / FDR / failed models: {metrics}",
        f"Reproducibility: {metadata.get('reproducibility_status')}; code tree SHA-256: {metadata.get('code_tree_sha256')}"]
    if results is not None:
        biological = results.loc[results.predictor.eq("domain_biological") & results.comparison_role.ne("")]
        for row in biological.itertuples():
            lines.append(f"Biological {row.comparison_role}: n={row.n_patients}, intervals={row.n_intervals}, beta={row.estimate}, SE={row.standard_error}, CI=[{row.ci95_low}, {row.ci95_high}], p={row.p_value}, status={row.model_status}.")
    lines += ["", *["Pending: " + item for item in pending], "", "STEP 14 CLOSURE STATUS: " + status]
    (dirs["qc"]/"14_closure_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_analysis_metadata(args, context_path, progression_consumed, dry_run):
    inputs = {name: getattr(args, name) for name in ("integrated", "baseline", "progression")}
    inputs["context"] = context_path
    inputs["variable_registry"] = getattr(args, "variable_registry", None) or Path(args.integrated).with_name("10_variable_registry.csv")
    hashes = {}
    for name, path in inputs.items():
        if path and Path(path).is_file():
            hashes[name] = sha256_file(path)
        else:
            hashes[name] = None
    return {"inputs": {name: str(path) if path else None for name, path in inputs.items()},
        "input_sha256": hashes, **runtime_code_fingerprint(),
        "input_origin": getattr(args, "input_origin", "canonical"),
        "run_started_utc": datetime.now(timezone.utc).isoformat(), "dry_run": dry_run,
        "output_backup_path": None,
        "progression_product_consumed": progression_consumed, "random_seed": RANDOM_SEED,
        "rule_versions": {"adjustment": ADJUSTMENT_RULE_VERSION, "composition": COMPOSITION_RULE_VERSION,
            "hypotheses": HYPOTHESIS_RULE_VERSION, "outcome_wide_fdr": FDR_RULE_VERSION,
            "composition_audit": COMPOSITION_AUDIT_RULE_VERSION, "duration": DURATION_RULE_VERSION},
        "configuration": {"minimum_events": args.minimum_events, "dry_run": dry_run,
            "overwrite": args.overwrite, "output_root": str(args.output_root)},
        "adjustment_selection_rule": ADJUSTMENT_SELECTION_RULE,
        "candidate_adjustment_levels": list(ADJUSTMENT_LEVELS),
        "support_gates": {"patients": MIN_PATIENTS_MODEL, "repeated_patients": MIN_REPEATED_PATIENTS,
            "events": args.minimum_events, "exposed": MIN_EXPOSED, "unexposed": MIN_UNEXPOSED,
            "exposed_events": MIN_EXPOSED_EVENTS, "cross_exposed_events": MIN_CROSS_EXPOSED_EVENTS,
            "intervals": MIN_INTERVALS, "events_per_parameter": EVENTS_PER_PARAMETER},
        "baseline_outcomes": "strictly subsequent assessments; trajectory requires two subsequent distinct times",
        "event_convention": EVENT_NOTE, "timevarying_model": TV_NOTE,
        "trajectory_method": "accepted MixedLM random intercept; prespecified Gaussian GEE fallback with all attempts retained",
        "lab_temporal_policy": "upstream episode-selected values dated at/before FROM only; anchor-day sensitivity",
        "context_path": str(context_path), "context_consumed": Path(context_path).exists(),
        "composition_provenance_manifest_present": False,
        "leave_source_domain_outcome_policy": {"from_state": "ESSDAI total minus weighted source domain at FROM",
            "to_outcome": "future ESSDAI total minus weighted source domain at TO",
            "composition_requirement": "complete evaluable concordant panels on both sides; no partial-panel certification contract available",
            "primary_bh_eligible": False, "sensitivity": LEAVE_SOURCE_SENSITIVITY},
        "cross_domain_heatmap_display_gate": 4,
        "fdr_policy": "q_value/q_value_family: historical family BH; q_value_outcome_wide: separate multiplicity sensitivity, never select the more favorable procedure",
        "versions": {"python": sys.version.split()[0], **{name: importlib.metadata.version(name) for name in
            ("pandas", "numpy", "scipy", "patsy", "statsmodels", "lifelines", "matplotlib", "pyarrow")}}}


def write_output_manifest(dirs, root, destinations=None):
    destinations = destinations or dirs
    records = [{"path": str((destinations[key] / path.name).relative_to(root)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        for key, directory in dirs.items() for path in sorted(directory.iterdir())
        if path.is_file() and path.name != "14_output_manifest.csv"]
    _write_csv(pd.DataFrame(records), dirs["qc"]/"14_output_manifest.csv")
