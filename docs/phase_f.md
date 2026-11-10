# Phase F execution and debugging

The [current release contract](release_readiness.md) governs complete source distribution, supervised v2 software evidence, explicit CPU/CUDA profiles, typed lineage and verified v2 resume diagnostics.

Scope: roadmap Steps 24-31. See the [specification](phase_f_implementation_plan.md) and
[acceptance report](phase_f_acceptance.md). Phase G/H experiments remain outside this phase.

## Environment

The optimization extra pins pymoo 0.6.2. The Windows/Python 3.12 environment is recorded in
requirements-phase-f.lock, which includes the existing Phase D lock. Install its additional
packages into the existing training environment:

    .venv/Scripts/python.exe -m pip install -r requirements-phase-f.lock
    .venv/Scripts/python.exe -m pip check

The existing CUDA torch pin may require the same CUDA package index used for Phase D on a
fresh environment. The implementation session installed pymoo against the existing D pins.
CLI discovery and A-C commands do not import torch, numpy or pymoo.

## Architecture and execution order

| Module group | Responsibility |
|---|---|
| optimization/config, contracts/phase_f, schemas/phase_f | Strict configuration and phase-specific records |
| chromosomes, initialization | Feasible client-keyed candidates and deterministic seeds |
| fitness | Actual trusted-model inference and round-local cache |
| pymoo_adapter, selection | Library search integration and fixed-zero compromise |
| aggregation, session | Existing aggregator contract and checkpointable E integration |
| diagnostics, replay | Cost measurements and isolated committed-round reproduction |
| storage, review | Recursive provenance and immutable scoped acceptance |
| pipelines/phase_f_* | Independent stage orchestration and lazy CLI routing |

The default config references the unchanged E configuration. The default search is population
24 plus eight batches of 24 offspring: 216 requests per successful round. Experiments do not
silently extend or reduce that budget. Finite infeasible model evaluations are counted;
infrastructure failures halt the run. Final-test and selection-validation data never enter fitness.

## Commands

All commands use scripts/edgefl.py and --config configs/phase_f.json. The arguments below are
workspace-relative paths to actual completion.json files produced by the named upstream stages.

| Command | Required additional arguments |
|---|---|
| prepare-phase-f | --phase-e-acceptance, --initialization |
| optimize-round | --prepared-f, --run, --round |
| run-evolution-federated | --prepared-f, --attack-plan |
| profile-search | --run, --round, --projection-runs, --projection-rounds |
| review-phase-f | --subject, --disposition, --rationale-file |
| validate-phase-f | --prepared-f, --run-review, --profile-review, --test-report |

run-evolution-federated also accepts --resume pointing to a committed resume-NNNN.json.
review-phase-f accepts --limitations-file; dispositions are acceptable, explained_negative,
or unresolved. Reviews cannot override failed execution. prepare-phase-f derives seed and
scope from existing E acceptance. Attack plans must match those inputs.

First prepare the F bundle, then execute a clean nsga2 run, profile one committed round and
review both outputs. validate-phase-f requires a current full A-F test report plus those reviews.
Use optimize-round to debug search over completed E or F evidence without changing reputation.

## Artifacts and failure diagnosis

Each unique attempt publishes completion.json last. An interrupted stage records failure.json.
A failed training round records failed_round.json, retains the last committed checkpoint and
does not advance reputation or previous selected weights.

aggregation-NNNN.json contains the exact request, client mapping, previous seed, search settings,
environment, weights, actual objective values, trusted metrics, candidate requests, cache
references, per-generation rank/crowding, final front, selection rationale and cost diagnostics.
Objective correlations use unique feasible evaluations. Missing or constant correlations have
explicit null/reason records. Boundary crowding uses a boolean instead of JSON Infinity.

round_index.json links each committed round's assessment, simulator, reputation and search
artifacts, including artifacts inherited through resume. Tampering with those artifacts, the
source dataset, configuration or calibration blocks reuse. Candidate identities do not depend
on artifact paths, which permits exact numerical replay across new attempt directories.

Check candidate_requests = cache_hits + actual_model_evaluations + pre_inference_failures
for completed searches. invalid_candidate_requests is an overlapping outcome count and must
not be added to that equation. Proposal retries and duplicate removal are separate.

Reputation still requires at least three valid scored clients. One/two-client simplex behavior
is a tested primitive, not an alternative low-support risk policy.

## Profiling interpretation

profile-search performs a separate warm-up and a fresh-cache search with the original round
seed. It checks the selected weights/objectives and generation trace against recorded results.
It records sampled process RSS and CUDA peaks, with construction/inference/search timings.
Nested search timing values must not be summed twice.

The cost projection uses explicitly supplied run and round counts. Estimates assume the same
workload and hardware and disclose omitted preprocessing, calibration, other methods and
retries. A fixture profile tests the execution path; only a representative accepted real-data
profile can establish the Phase G scaling prerequisite.

## Compatibility and tests

Run:

    .venv/Scripts/python.exe scripts/check_phase_f.py

The runner executes A-D, E, then F, preserving prior reports by content hash and publishing
current D/E/F evidence. No commits, staging or pushes are part of this workflow.

The shared engine now handles failed RoundResult records and E exposes an aggregator factory.
These changes, plus E acceptance revalidation, invalidate affected D/E artifacts under existing
fingerprint rules. Regenerate them in dependency order; keep previous evidence as history.
The real-data B-to-C feasibility gate remains mandatory and is not solved by these fixture tests.
