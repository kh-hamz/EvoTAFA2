# Phase E software acceptance

> Distribution note (2026-11-09): paths labeled local material refer to historical generated evidence or separately acquired dataset attachments. They are not packaged release dependencies or current acceptance. Use the current release-readiness and software-release-check guides for executable requirements.

Current acceptance follows the [2026-11-09 release contract](release_readiness.md). Counts and dated results below are historical. Current learning requires newly completed v2 evidence for every required identity in its explicit device profile; G additionally needs the unmocked post-suite acceptance smoke.

Scope: roadmap Steps 18-23. Implementation and verification completed on 2026-10-05.

## Result

**Software regression gate: PASS.**

Command: `.venv/Scripts/python.exe scripts/check_phase_e.py`

| Suite | Tests | Failures | Errors | Skipped |
|---|---:|---:|---:|---:|
| Existing A-D regressions | 107 | 0 | 0 | 0 |
| Phase E numerical and integration checks | 27 | 0 | 0 | 0 |
| Total | **134** | **0** | **0** | **0** |

The runner reported 221.063 seconds for A-D and 612.931 seconds for E. These are fixture
test durations, not measurements of the full real-data experimental workload.

Machine-readable evidence:

- Full A-E report (local material, excluded from source release: `../reports/generated/phase_e_tests.json`)
- Current A-D report (local material, excluded from source release: `../reports/generated/phase_d_tests.json`)

The runner preserves previous report contents under `reports/generated/history/` before
publishing current results. Generated reports are gitignored; this document records the result
for versioned documentation. Rerun the command after relevant code or regression changes.

Verified fingerprints:

| Evidence | SHA-256 |
|---|---|
| E implementation and shared dependencies | `709dbfe5d3b8298dbc990f65dba7c2de614a4f18df4af5d4e96be2b558e5d951` |
| Regression sources and runner | `26d64358d0b60844beb95dbdd9a330bbe8d3f68b23b78985cf7a8f0e08aeda8f` |
| Shared D implementation | `5630159422f6f18c0838d91ab92b13cfecf8d40e762d33f47f22213a8ce83cb1` |

## Implemented scope

- Immutable original-label metadata aligned with verified Phase D arrays.
- Deterministic label flipping, targeted flipping, sign flipping, scaling, norm-matched noise,
  and intermittent sign flipping, plus a clean control.
- Trusted macro-F1 quality, diagnostic metrics, and supported/shrunk expertise.
- Three raw risk signals, clean calibration fitting, independent audit, and frozen normalization.
- Prior-round reputation, explicit invalid-submission penalty, absence/staleness handling.
- Fixed-coefficient adaptive and frozen weighting over registered counts.
- Independent preparation, planning, pilot, calibration, reassessment, training, review and
  scoped-validation commands.
- Verified resume for comparison runs and clean pilots, including inherited round artifacts.

No new third-party dependency was introduced. The common engine uses injected federated
sessions; existing foundation records and A-C data algorithms retain their contracts.

## Evidence covered

The 19 E component tests check independent numerical expectations, deterministic attacks,
immutable label overlays, original attack-type expertise, missing support, zero vectors,
even medians, degenerate calibration, prior reputation, invalid/absent distinctions,
weight floors, actual weighted model updates, partial participation and failed first-round
freeze behavior. Scoring remains unchanged when simulator truth alone changes.

The eight E integration tests cover:

- All seven conditions with FedAvg, adaptive and frozen weighting, 21 matched fixture cases.
- Scoped acceptance and rejection when a required comparison or current test fingerprint is missing.
- FedProx, median, trimmed mean and FLTrust adapter interoperability.
- Binary and multiclass execution.
- Exact model equality for CPU frozen-weight resume and CUDA adaptive-weight resume.
- Resume at an already completed boundary and repeated resume without losing session state.
- Resumed clean pilots reproducing the same fitted calibration.
- Reassessment of current and inherited rounds.
- Source/calibration tampering, unresolved reviews and invalid configuration rejection.
- Invalid-submission penalties, failed-round checkpoint retention and review rejection.
- Forbidden data roles and lazy CLI imports without training dependencies.

The shared-session extraction also passed all existing D tests and A-C stabilization checks.
Only phase-availability assertions in A/C were updated to reflect E's implemented catalogue.

## Issues corrected during verification

1. Completed-boundary resume initially retained the model but omitted E session state. It now
   preserves the complete checkpoint state.
2. Simulator attack coverage and earlier assessment records now survive resume chains through
   checkpointed counters and a hash-verified round index.
3. A failed first aggregation cannot persist newly computed frozen weights.
4. Historical catalogue expectations were updated to include E, with F-H still planned.

## Real-data and research limits

**Real-data Phase E acceptance has not been established.** The existing B-to-C feasibility
block remains outside this implementation. Real experiments require a fresh source-verified
C PASS and applicable complete, reviewed D acceptance. Shared learning edits change D's
implementation fingerprint, so affected historical D artifacts must be regenerated before reuse.

Synthetic fixtures exercise validation and failure paths. They do not prove that the downloaded
dataset satisfies provenance/split requirements, that clean learning is adequate on real data,
that risk flags identify poisoning reliably, or that adaptive weighting converges.

Full-size memory/runtime, 100-round real calibration pilots, specialist false-positive behavior,
and real poisoning resistance remain unmeasured. Binary/multiclass research acceptance is scoped
separately; five-seed/scenario sweeps, NSGA-II, external datasets and final-test evaluation remain
assigned to later phases. No repository commit or push was performed for this implementation.

See [the execution guide](phase_e.md) and [the approved specification](phase_e_implementation_plan.md).
