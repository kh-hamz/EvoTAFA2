# Phase F implementation acceptance

Current acceptance follows the [2026-11-09 release contract](release_readiness.md). Counts and dated results below are historical. Current learning requires newly completed v2 evidence for every required identity in its explicit device profile; G additionally needs the unmocked post-suite acceptance smoke.

Recorded: 2026-10-08.

## Verdict and scope

Phase F, roadmap Steps 24-31, is implemented and passes the complete A-F software regression suite. This is software acceptance using controlled fixtures. It does not establish real-data readiness, learning convergence, poisoning robustness, or research efficacy.

The real-data B-to-C acceptance gate remains a prerequisite for model experiments. Existing unresolved real-data provenance and feasibility requirements have not been relaxed. Affected upstream D/E artifacts must be regenerated and accepted with their current lineage before production Phase F preparation can succeed. No Phase G/H experiments, external-dataset validation, or final-test evaluation were performed.

See [implementation guide](phase_f.md) and [approved implementation plan](phase_f_implementation_plan.md).

## Final verification

Command, from the repository root:

```powershell
.venv/Scripts/python.exe scripts/check_phase_f.py
```

Exit code: `0`.

| Suite | Tests | Result | Recorded suite duration |
| --- | ---: | --- | ---: |
| A-D | 107 | PASS | 216.191 seconds |
| E | 27 | PASS | 556.317 seconds |
| F | 27 | PASS | 589.817 seconds |
| Total | 161 | PASS | 1,362.325 seconds |

Failures: **0**. Errors: **0**. Skipped: **0**. Durations are the enclosing suite measurements in the generated report, including small harness overheads.

Machine-readable evidence: `reports/generated/phase_f_tests.json`. The checker also refreshes the D/E regression reports and preserves prior report bytes in `reports/generated/history`. Generated reports are local artifacts, not tracked source documentation.

Final implementation SHA-256:

```text
17377fcc419d227303a32de796c7f9bce8165b712e5dea4aaf1a424138c9f993
```

Final regression SHA-256:

```text
c489bf74938c91b0743f66fadf2aaefc43b8a4da6206022453b004b22d7c5410
```

Environment: Windows 11, Python 3.12.6, NumPy 2.5.3, pymoo 0.6.2. Exact optimization dependencies are pinned in `requirements-phase-f.lock`, which includes the existing Phase D lock. Dependency installation preserved the existing D pins; `pip check` reported no broken requirements. The generated report records the full search package environment.

## Implemented boundaries

- `src/edgefl/optimization/` owns configuration, chromosomes, initialization, actual-model fitness, pymoo integration, selection, aggregation, evolutionary sessions, diagnostics, storage, replay, and review.
- `src/edgefl/pipelines/phase_f_*.py` exposes separate preparation, round optimization, federated execution, profiling, review, and validation commands.
- `src/edgefl/contracts/phase_f.py`, `src/edgefl/schemas/phase_f.schema.json`, and `configs/phase_f.json` define the versioned configuration and artifact boundaries.
- The existing training engine is reused. Phase E exposes its aggregation factory and reusable scope validation so Phase F can inherit assessment and reputation behavior without duplicating the training loop.
- A failed search retains the previous global model, reputation state, and prior selected weights. It is recorded as a failed round and cannot receive successful review.
- Candidate traces are stored in indexed per-round artifacts. Checkpoint history holds compact search diagnostics and references, avoiding duplication of full candidate histories.

## Verified behavior

### Search and objective components

- Bounded-simplex repair, feasibility, translation behavior, idempotence, single-client and two-client boundary cases, malformed input rejection, and canonical candidate identity.
- Equal influence per supported expertise class, unsupported-class handling, zero-expertise behavior, reproducible unique initialization, participant changes, and bounded refill failure reporting.
- Fitness from the actual aggregated model rather than averages of client metrics; trusted-data role restrictions; benign support and sample-count requirements.
- Round-local exact caching, fresh evaluation after changed assessments, numerical candidate failure accounting, and propagation of infrastructure errors.
- Four minimization objectives: classification error, benign false-positive rate, weighted poisoning risk, and weighted unreliability from prior reputation.
- pymoo non-dominated sorting, crowding behavior, rank-first tournament selection, elitist survival, and deterministic search without mutating the global NumPy random state.
- Default request budget of 216, consisting of 24 initial candidates and eight batches of 24 offspring. Actual inference count is reported separately because cached candidates need no repeated inference.
- Fixed-zero ideal-point compromise with fixed unit scales and equal Euclidean weights; deterministic error, FPR, and candidate-ID tie breaks; rejection when no feasible candidate exists.

### Pipeline and state integration

- Full binary fixture pipelines pass the source and artifact verification gates, including the existing Phase E comparison acceptance prerequisite.
- Clean evolutionary execution, E/F round replay, measured search profiling, scoped review, and final acceptance pass together.
- CPU checkpoint resume under sign-flip poisoning reproduces the uninterrupted result, including completed-round boundary behavior and inherited round references.
- Failed search rollback and partial participation preserve the required model, reputation, client mapping, and prior-weight semantics.
- Changed source, calibration, round artifacts, resume environment, and stale software acceptance are rejected.
- Strict configuration, unresolved-review rejection, and lazy CLI routing are covered.
- CUDA search replay passes. CUDA checkpoint resume is also verified through the actual shared training engine and `EvolutionSession` as a component integration fixture.
- Multiclass actual-model search passes, including missing class support. This is a search component fixture, not a full multiclass Phase F gated pipeline.

### Compatibility

All existing A-E regression suites pass on the final Phase F revision, including Phase E multiclass pipeline and CUDA resume coverage. No dataset acceptance rule or baseline algorithm was changed to obtain this result.

## Stabilization performed during verification

- Canonicalized signed zero in candidate identity so numerically identical chromosomes deduplicate consistently.
- Corrected a test expectation to Phase E's existing `ordinary_nonparticipation` label and checked that absent-client values remain unchanged.
- Normalized schema-valid integral numeric counts to Python integers before use and canonical hashing, including values such as `8.0`.
- Reused one verification memo within a command to avoid duplicate upstream artifact verification while retaining all required checks.
- Kept full candidate diagnostics in indexed artifacts and compact references in checkpoint history.

The final complete regression run includes these changes. Earlier passing reports are historical evidence rather than acceptance for a different source revision.

## Remaining empirical limits

Fixture profiling exercises the actual candidate model-evaluation path, warmup, cache accounting, runtime measurement, and memory diagnostics. It does not provide a production Edge-IIoTset search-cost estimate. Runtime projections are conditional on the explicitly supplied run/round counts and the same workload and hardware assumptions.

Real-data search profiling must occur after upstream acceptance and before scaling experiments. Clean-learning evidence, comparisons, multiple-seed confidence intervals, and generalization conclusions remain governed by the roadmap and their respective phase gates. Passing these software tests does not imply those empirical outcomes.
