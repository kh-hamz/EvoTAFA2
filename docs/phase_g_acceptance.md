# Phase G implementation acceptance

Current acceptance follows the [2026-11-09 release contract](release_readiness.md). Counts and dated results below are historical. Current learning requires newly completed v2 evidence for every required identity in its explicit device profile; G additionally needs the unmocked post-suite acceptance smoke.

Recorded: 2026-10-11.

## Scope and verification status

Phase G implements roadmap Steps 32-35 and the approved preparation portion of Step 36.
It provides experiment orchestration and development reporting over the existing A-F
pipelines. It does not execute the Phase H freeze, access final tests, or implement
CICIoT2023 replication.

The approved Phase G software scope is implemented and verified: **180 tests passed,
with zero failures, errors or skips**. This is software acceptance, not completion of
the real-data research experiments.

The initial complete run exposed one queue defect: its worker received absolute CLI
paths, while the CLI requires workspace-relative paths. The launcher now normalizes
configuration and resume arguments without weakening path validation. The actual
subprocess queue and completed-case reuse regression both pass after this correction.

See the [approved specification](phase_g_implementation_plan.md),
[execution guide](phase_g.md), and [commit sequence](phase_g_commit_sequence.md).

## Implemented architecture

- `contracts/phase_g.py` defines immutable case identities and matrix constants.
- `experiments/` separates compilation, upstream dependencies, preparation, trusted panels,
  session composition, immutable storage, profiling, reviews, reporting and handoff.
- `pipelines/phaseG/` exposes independent commands for debugging each stage.
- Domain-owned SearchPolicy and TrustPolicy compose the existing F/E sessions and retain
  their default behavior. Policies support the specified ablations, including objective
  masks, random search, capped/uncapped weights and shared clipping.
- The sequential scheduler uses isolated processes, a SQLite event ledger and exclusive
  ownership. Scientific evidence remains in verified artifacts, not ledger status.
- Research execution preserves applicable B/C, D, full E comparison, and F acceptance
  prerequisites. Cost reviews bind prepared cases and the measured execution runtime.

Pipeline imports and fingerprints follow the current phase-specific folder organization,
including `phaseF/`. Default A-F configurations are not rewritten by matrix compilation.

## Default specification compiled successfully

| Item | Count or result |
| --- | ---: |
| Primary clean comparisons | 320 |
| Primary attack comparisons | 480 |
| Primary matrix total | 800 |
| Ablation study memberships | 900 |
| Sensitivity study memberships | 2,520 |
| Unique cases across configured studies | 3,270 |
| Poisoning cases missing a clean companion | 0 |
| Nominal upstream training attempts before reuse | 6,600 |
| Prepared real-data cases registered in this preflight | 0 |
| Capture-fold registration | Missing |

Study memberships overlap. They are not additional unique runs. The upstream count covers
200 declared scopes with 33 nominal training attempts each, before verified reuse, policy
pilots, retries or registered capture folds. It is not a measured compute forecast.
The G queue executes prepared G cases. Missing upstream work is executed through the
existing A-F commands and must receive its applicable reviews; compilation does not run
or approve those prerequisites automatically. Cost reports count unique referenced
upstream training attempts separately from projected G execution.

Compiled matrix ID:

```text
65fcb6d935de23a9e5df313d50633d48e7b1b9650b93b19ba9d75b96cb23940b
```

Its local artifacts are under `runs/phase_g/<matrix-id>/`. Compilation publishes frozen
cases, study memberships, prerequisite inventories and isolated C-F configuration files.
The unbound default preflight returned `BLOCKED`, with 0 ready cases out of 3,270.
`reports/generated/phase_g_default_preflight.json` records the current compilation and
preflight completion paths. Earlier compilations remain historical evidence.

## Evidence boundaries

The integration fixtures exercise actual model training, aggregation, policy calibration,
resume, source verification, profiling, explicit reviews and checkpoint eligibility. Their
synthetic evidence is labeled and cannot authorize research. The half-panel fixture uses
eight distinct trusted observations; unsupported smaller panels remain rejected by the
production guard and a dedicated regression test.

Source changes, altered policies, incompatible clean evidence and unresolved reviews must
be rejected. Clean reviews bind actual data, initialization, trusted membership and
participation, while allowing the deliberately different poisoning plan.

## Final software verification

| Evidence | Tests | Result |
| --- | ---: | --- |
| Current A-F regression evidence | 161 | PASS |
| Complete G rerun after the queue correction | 19 | PASS |
| Combined current evidence | 180 | PASS |

The final verification reused the successful A-F report only after its implementation,
regression and environment checks confirmed that it remained current. The correction
changed G's launcher only. All seven G test modules were rerun, including their full
integration fixture. The G report records this verification mode and the exact SHA-256
of the reused F report. Its own current implementation and regression checks also pass.

For a single-command complete A-G rerun:

```powershell
.venv/Scripts/python.exe scripts/check_phase_g.py
```

Machine-readable reports are written to `reports/generated/phase_d_tests.json` through
`phase_g_tests.json`. Earlier report bytes are preserved in `reports/generated/history`.
The interrupted session inflated elapsed suite timing. Those wall-clock durations are
not model or search performance benchmarks.

Final G implementation SHA-256:

```text
a4c7c7fdad32270534050b90e29f77139ab192bb42787d035221f786ba71d2be
```

Final regression SHA-256:

```text
248628968fd7fc81e1bfd51baa89727c6d34038bef25931d981b9aa23f1dc391
```

`git diff --check` also completed successfully. The verified G behavior includes CPU
resume, CUDA search replay, actual-model random-search budgets, source/policy rejection,
clean-input matching, clipped calibration, trusted subsets, isolated workers, current
runtime checks, batch review, paired statistics, scoped acceptance and handoff. Previous
failed reports remain historical evidence and do not authorize execution.

## Research work that remains gated or deferred

- No accepted real-data bindings were supplied for the default matrix. The previously
  documented B/C data-feasibility block was not resolved or bypassed by this implementation.
- Applicable artifacts must be regenerated and reviewed under their current source,
  configuration and implementation lineage before execution.
- Representative real-data measurements and explicit cost review are required before
  queued scaling. Profiles disclose unmeasured preparation costs and exclude future retries
  from estimates instead of assuming either has zero cost.
- Protocol B capture folds must be registered and their fold-specific models prepared.
  Held-out capture scoring remains in Phase H after its protocol freeze.
- CICIoT2023 replication remains explicitly deferred. Scoped acceptance does not claim
  completion of the original roadmap's entire Phase G.
- Development confidence intervals and fixture success do not establish convergence,
  poisoning robustness, research superiority or final-test performance.
