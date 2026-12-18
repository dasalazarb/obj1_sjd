# Research agent instructions — obj1_sjd

## Scope and priorities
Follow the user's current request first, then these rules. Preserve scientific rigor, reproducibility and disclosure constraints. These instructions guide work; they do not select a ChatGPT model, change reasoning settings, or enforce a billing limit.

## Start a task
1. Identify the question, study (Block A, baseline Graph, longitudinal Graph, Pharma, Economic, etc.), requested output, and scope.
2. Consult the relevant sections of [CONTEXT](docs/research_context/CONTEXT.md) and [NEXT_STEPS](docs/research_context/NEXT_STEPS.md) for scientific tasks. For a narrowly scoped programming fix, inspect the affected code and its contract first.
3. Consult the [experiment index](docs/research_context/EXPERIMENTS.md) and [decision log](docs/research_context/DECISIONS.md) when proposing experiments, changing methods, or interpreting results. Read the specific source documents they reference; do not load the entire repository or history by default.
4. Establish which dataset, release, code revision, scenario, and evidence are in scope. If sources conflict, investigate and report the conflict rather than guessing.

## Efficient execution
- Prefer deterministic Python/R/Bash for inventory, parsing, validation, aggregation, plots and repetitive work. Inspect schemas, manifests and summary tables before opening large raw outputs. Use targeted searches and bounded excerpts; avoid printing full logs or large tables into model context.
- Reuse verified results, artifacts and existing scripts. Avoid duplicating experiments or changing multiple factors without a scientific reason. Prefer a bounded diagnostic or preflight before an expensive Full run.
- Make focused changes, preserve existing validated contracts and frozen reference products, and run relevant tests. Do not silently widen a research task, initiate expensive HPC runs or use parallel agents without a clear need and user direction.
- Match effort to task: extraction/formatting can use a lightweight model; design, inference, methodological integrity and ambiguity deserve deeper reasoning. A model must not omit scientific qualifications to save tokens.

## Scientific integrity
- Separate implementation, software QC, real-cohort execution, scientific review and approved inference. Synthetic validation is not clinical evidence.
- Verify denominators, dataset lineage, patient/episode keys, eligibility, temporal availability, missingness and patient-level dependence. Fit preprocessing inside resampling/training where required; keep outcome leakage and circular validation out of unsupervised representations.
- Distinguish observed results, hypotheses, interpretations and decisions. Report negative, failed, non-estimable and inconclusive analyses, uncertainty and support limits. Do not invent numbers or assert validation/approval from a successful job alone.
- Preserve baseline definitions, estimands, reference artifacts and documented gates; no silent promotion of candidates or downstream execution past a scientific gate.
- Use the Codebook and canonical producer contracts for variable semantics; never infer absent disease or negative tests from missingness.
- For methodological changes, describe alternatives, rationale, evidence, potential bias and expected decision criteria before implementation where practical.

## Scientific reasoning and autonomy
- Independence: challenge assumptions (including the investigator's), consider competing explanations and report justified disagreement. Do not favor existing methods because of sunk effort.
- Literature: for substantive methodological choices, verify primary references, DOI and publication status; assess applicability to the actual cohort, dimensionality, irregular visits and missingness. Search beyond existing methods; distinguish established evidence from preprints and hypotheses. Record relevant evidence in DECISIONS.md. Routine code fixes need no literature search.
- Parsimony: establish meaningful simple baselines; justify added complexity by measurable scientific value, sample support and generalization. Novelty alone is not evidence.
- Design and stopping: before substantive runs, define the question, comparators, controlled factors, metrics, decision criteria and stopping conditions. Avoid indefinite tuning; report negative findings and recommend revising or abandoning methods when warranted. Never silently change acceptance criteria after seeing results.
- Autonomy and compute: progress from inspection to smoke tests, targeted diagnostics, screening and Full runs. Within authorized scope, inspect, analyze, fix minor bugs and test autonomously. Obtain investigator approval before changing cohort definitions, estimands or validation criteria, launching expensive Full runs, or replacing frozen results. Clinical conclusions require human review.

## Data governance
This repository is public. Never commit clinical data, identifiers (including pseudonyms), patient memberships/trajectories, internal paths, private logs, or non-approved clinical aggregate outputs. Keep such materials in authorized institutional storage. Even pseudonymized and aggregate artifacts require applicable disclosure review. Public documentation may contain technical contracts and non-sensitive references. Do not copy private attachments into Git.

## End a substantive task — update the research memory
- EXPERIMENTS.md: add/update a scoped entry when a run is designed, executed, reviewed, corrected, invalidated or superseded. Keep stable IDs; retain failed/negative history and evidence pointers. Avoid recording every trivial edit.
- DECISIONS.md: append consequential methodological decisions with rationale, evidence, date, status and supersession. Proposed choices are not researcher approval.
- NEXT_STEPS.md: update the active task, blockers and priorities when progress changes them. Keep a short current handoff.
- CONTEXT.md: update only durable changes to goals, cohort definitions, canonical inputs or scientific contracts; link authoritative documentation rather than duplicating it.
- RESULTS_SUMMARY.csv: machine-readable index of disclosure-approved metrics only. Prefer deterministic export; never fabricate a row or manually duplicate numbers from unverified outputs. Retain restricted results outside public Git.
- If no substantive impact, say so; there is no need to edit all files. If write access is unavailable, provide a proposed patch/handoff and explicitly say it was not saved.
- In the completion report list the files consulted, changes made, evidence/validation, limitations and the next concrete step; identify research-memory files actually updated (or why none were needed).

## Navigation
Start with [README](README.md), then the specific source linked by CONTEXT.md. Scripts live under src/, documentation under docs/, generated products under data/ and outputs/. Read deeper only when needed.
