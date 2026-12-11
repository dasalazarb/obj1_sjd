"""Private OBJ1 worker for the no-argument comparator entrypoint."""

from __future__ import annotations

from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter, process_time
import resource
import sys
import traceback
import warnings

from .artifacts import (
    CONTEXT, INTEGRATION, MASTER, MEMBERS, QC, ROOT, SEMANTIC, Blocked,
    PhaseContext, fingerprint, hash_file, read_json, runtime, write_json,
)

PHASES = {
    "clinical_features": "clinical_features",
    "integration": "integration",
    "semantic_harmonization": "semantic_harmonization",
    "downstream_validation": "validation",
}
COMMON_PRODUCERS = {
    "clinical_features": ("_01_serological_profile", "_06_overlap_glandular", "_08_build_medications",
                          "_09_pros_longitudinal", "_10_build_integrated_longitudinal_dataset"),
    "integration": ("_08_build_medications", "_10_build_integrated_longitudinal_dataset"),
}


def _inputs(ctx: PhaseContext) -> tuple[dict[str, Path], dict[str, Path]]:
    from .clinical_features import FEATURE_FILES

    code = {
        path.name: path
        for path in (Path(__file__), Path(__file__).with_name("artifacts.py"),
                     Path(__file__).with_name(f"{PHASES[ctx.phase]}.py"), Path(__file__).with_name("reporting.py"))
    }
    src = ctx.root / "src"
    if ctx.phase == "clinical_features":
        names = ("membership", "comparator", "history", "labs", "baseline_long", "baseline_wide",
                 "ctdb", "row_map", "mrn_linkage", "medications:11D", "medications:15D")
        paths = dict.fromkeys((
            "src/00_build_visit_spine.py", "src/block_A/01_serological_profile.py",
            "src/block_A/01_extended_clinical_phenotype.py", "src/block_A/01_essdai_esspri.py",
            "src/derivations/overlap_flags.py", "src/derivations/pro_scoring.py", "common.py",
        ))
        code.update({path: ctx.root / path for path in paths})
        code.update({str(path.relative_to(ctx.root)): path for path in
                     src.glob("block_A/audit/08_medications/legacy/08_treatment_audit*.py")})
        code.update({str(path.relative_to(ctx.root)): path for path in
                     src.glob("block_A/audit/08_medications/legacy/_treatment_classification*.py")})
    elif ctx.phase == "integration":
        names = ("membership", "sjd_master", "sjd_context")
        code["clinical_features.py"] = Path(__file__).with_name("clinical_features.py")
    elif ctx.phase == "semantic_harmonization":
        names = ("comparator", "labs", "sjd_spine", "sjd_share", "sjd_effective")
        code.update({str(path.relative_to(ctx.eda)): path for path in [
            ctx.eda / "src/common.py", ctx.eda / "src/20b_btris_baseline_labs.py",
            *(ctx.eda / "src/_internal/s20b_btris_baseline_labs").glob("*.py"),
        ]})
        for name in ("clinical_features.py", "integration.py", "validation.py"):
            code[name] = Path(__file__).with_name(name)
    else:
        names = ("membership", "comparator", "labs", "sjd_master", "sjd_context",
                 "sjd_spine", "sjd_share", "sjd_effective")
        for name in ("integration.py", "semantic_harmonization.py", "clinical_features.py"):
            code[name] = Path(__file__).with_name(name)
    data = {name: ctx.inputs[name] for name in names}
    if ctx.phase == "integration":
        data.update({name: ctx.root / path for name, path in FEATURE_FILES.items()})
    elif ctx.phase in ("semantic_harmonization", "downstream_validation"):
        data.update({str(path): ctx.root / path for path in [
            INTEGRATION / MASTER, INTEGRATION / CONTEXT, INTEGRATION / MEMBERS,
            INTEGRATION / "10_variable_registry.csv", FEATURE_FILES["episodes"],
        ]})
    if ctx.phase == "downstream_validation":
        from src._internal.semantic_harmonization.effective_values import EFFECTIVE
        data.update({name: ctx.root / SEMANTIC / name for name in (EFFECTIVE, "to_share.csv")})
        data["unit_audit"] = ctx.root / QC / "integration/10_shared_lab_units.csv"
    for package in COMMON_PRODUCERS.get(ctx.phase, ()):
        directory = src / "_internal" / "block_A" / package
        code.update({str(path.relative_to(ctx.root)): path for path in directory.rglob("*.py")})
    return data, code


def run(ctx: PhaseContext) -> dict:
    """Verify dependencies and return a prepared publication for the EDA publisher."""
    module = import_module(f"{__package__}.{PHASES[ctx.phase]}")
    data, code = _inputs(ctx)
    dependency_hashes = fingerprint(data)
    optional = {"sjd_master", "sjd_context"} if ctx.phase == "integration" else set()
    for name, value in dependency_hashes.items():
        if value is None and name not in optional:
            raise Blocked(f"Missing {name}: {data[name]}")
    identity = dict(inputs_sha256=dependency_hashes, producer_sha256=fingerprint(code),
                    runtime_versions=runtime())
    args = ()
    if ctx.phase == "semantic_harmonization":
        cfg = module.comparator_config(ctx)
        resources, semantic_components = module.semantic_identity(ctx, cfg)
        semantic = module.digest(semantic_components)
        identity["semantic_sha256"] = semantic
        args = cfg, resources, module.cache_identity(ctx, semantic, dependency_hashes)
    if ctx.phase == "downstream_validation":
        identity["canonical_sjd_before"] = ctx.protected

    manifest_path = ctx.root / ctx.manifest
    if manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            prior = read_json(manifest_path)
        except (OSError, json.JSONDecodeError):
            prior = {}
        if not isinstance(prior, dict):
            prior = {}
        products = prior.get("outputs_sha256", {})
        valid_previous = all(not Path(name).is_absolute() and ".." not in Path(name).parts and
                             (ctx.root / name).resolve() == ctx.root / name for name in products)
        if valid_previous and prior.get("identity") == identity:
            actual = fingerprint({name: ctx.root / name for name in products})
            if products == actual and all(actual.values()):
                return {"status": "REUSED", "manifest": str(manifest_path), **prior["results"], "publish": {}}

    details, files = module.run(ctx, *args)
    if fingerprint(data) != dependency_hashes or fingerprint(code) != identity["producer_sha256"]:
        raise ValueError("A phase input or shared producer changed while the comparator artifacts were staged")
    if ctx.phase == "semantic_harmonization":
        _, after = module.semantic_identity(ctx, args[0])
        if module.digest(after) != identity["semantic_sha256"]:
            changed = module.changed_identity_components(semantic_components, after)
            raise ValueError("Semantic identity changed during comparator calculation: " + ", ".join(changed))
    products = fingerprint({str(path): ctx.work / path for path in files})
    if not all(products.values()):
        raise ValueError("Comparator producer returned an incomplete publication")
    write_json(ctx.staged(ctx.manifest), dict(identity=identity, results=details, outputs_sha256=products))
    published = {str(path): hash_file(ctx.work / path) for path in [*files, ctx.manifest]}
    return {"status": "EXECUTED", "manifest": str(manifest_path), **details, "publish": published}


def main(request: Path, response: Path) -> None:
    """Exchange only paths, fingerprints and non-identifying summaries."""
    job = read_json(request)
    root = Path(job["obj1"])
    if root != ROOT:
        raise ValueError("Comparator worker and output checkout differ")
    ctx = PhaseContext(root, Path(job["eda"]), request.parent, job["phase"],
                       {name: Path(path) for name, path in job["inputs"].items()}, job["protected"])
    started, cpu = perf_counter(), process_time()
    observed_warnings = Counter()
    with warnings.catch_warnings():
        show_warning = warnings.showwarning

        def count_warning(message, category, filename, lineno, file=None, line=None):
            observed_warnings[category.__name__] += 1
            show_warning(message, category, filename, lineno, file=file, line=line)

        warnings.showwarning = count_warning
        try:
            result = run(ctx)
        except (Blocked, FileNotFoundError, PermissionError) as error:
            result = {"status": "BLOCKED", "reason": str(error)}
        except ImportError as error:
            result = {"status": "BLOCKED", "reason": f"Unavailable import: {error.name or type(error).__name__}"}
        except Exception as error:
            locations = " > ".join(f"{Path(frame.filename).name}:{frame.lineno} ({frame.name})"
                                   for frame in traceback.extract_tb(error.__traceback__))
            result = {"status": "FAILED", "reason": f"{type(error).__name__}: {locations}"}
            if type(error) is ValueError and str(error).startswith((
                "Incompatible shared", "unclassified upstream variables",
                "Semantic identity changed during comparator calculation:",
            )):
                result["reason"] += f" ({error})"
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["resources"] = dict(duration_seconds=round(perf_counter()-started, 3),
                               cpu_seconds=round(process_time()-cpu, 3),
                               peak_ram_mib=round(rss / (1024**2 if sys.platform == "darwin" else 1024), 2),
                               gpu="N/A")
    if observed_warnings:
        result["runtime_warnings"] = dict(observed_warnings)
    write_json(response, result)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
