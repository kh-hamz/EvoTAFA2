# Phase G execution and debugging

The [current release contract](release_readiness.md) governs complete source distribution, supervised v2 software evidence, explicit CPU/CUDA profiles, typed lineage and verified v2 resume diagnostics.

Phase G owns experiment management and development studies. See [the approved specification](phase_g_implementation_plan.md). Independent-capture models are prepared here, but their locked tests are evaluated in H. CICIoT2023 Step 37 remains deferred.

## Architecture

`experiments/` contains configuration, matrix compilation, dependency/configuration generation, source-verified preparation, trusted subviews, policy resolution, sessions, queue/ledger, immutable storage, profiles, reviews, development reporting and H handoff. `pipelines/phaseG/` contains thin command entrypoints, matching the repository's phase folders. Search and trust policy dataclasses remain in their domain packages; earlier phases do not import the scheduler.

The shared training engine is reused. Optional policies retain A-F defaults. NSGA-II and random search use the same actual-model evaluator and pymoo Pareto sorting. All four objective measurements remain named; active masks control ranking, crowding, compromise and tie-breaking. Removing direct risk also removes its adaptive-initialization factor; objective-only removal does not.

Dependencies are the existing Phase F lock, including pymoo, scipy, torch, numpy and psutil. SQLite and subprocess management use the Python standard library. No cluster service or new framework is required.

## Software verification first

```powershell
.venv/Scripts/python.exe scripts/check_phase_g.py
```

This writes current D/E/F/G regression evidence and archives old reports by content hash. Research model execution requires the current passing `reports/generated/phase_g_tests.json`, in addition to the applicable upstream acceptance. Fixture-only configurations cannot release a production cost gate or establish research completion.

## Compile and resolve upstream evidence

```powershell
.venv/Scripts/python.exe scripts/edgefl.py compile-experiments --config configs/phase_g.json
```

The returned completion indexes:

- `specification.json`, the exact experiment configuration.
- `cases.json`, unique cases, study memberships and reference IDs.
- `dependencies.json`, applicable full upstream gates and nominal prerequisite counts.
- `configuration_bindings.json`, case-to-scope/configuration mapping.
- `configurations/<scope-id>/phase_c.json` through `phase_f.json`, isolated C-F settings. Existing default configs are not rewritten.

The primary comparison block has 800 runs. Calibration, D/E/F acceptance, ablations, sensitivity and capture preparation are additional work. Nominal upstream counts are not added blindly to comparisons because completed applicable evidence may overlap.

Run the existing C-F preparation/execution/review commands using these generated configurations, or bind already accepted evidence with exactly matching scope. B/C recovery is not part of G. The dependency report identifies what is missing; it does not authorize or fabricate reviews. The queue runs prepared G cases, not unresolved upstream recovery or human review steps.

An individual binding JSON contains workspace-relative paths:

```json
{
  "phase_f_config": "path/to/accepted/phase_f.json",
  "phase_f_acceptance": "path/to/validate-phase-f/completion.json"
}
```

For relevant studies, add `clipping_review`, `calibration_review`, and/or `clean_review`, each pointing to an individual G review completion. Keep every binding revision in a new file: prepared artifacts retain the original file hash.

```text
prepare-experiment --config ... --matrix ... --case <case-id> --binding ...
```

Preparation rechecks the full F acceptance, which rechecks the applicable E 21-run gate, calibration, initialization and source-verified C data. It verifies task, seed, scenario, features, clients, training parameters and attack settings. Research requires partition seed equal to the comparison seed and global seed 42. The `A` case slot resolves to `protocol_a`; registered Protocol B names are explicit.

Derived `panel.json`, `attack_plan.json`, `schedule.json`, `policies.json` and calibration identities are immutable. A BLOCKED preparation can support appropriate prerequisite operations but cannot train a comparison run.

## Panel, clipping and risk-component studies

Quarter/half panels use deterministic per-original-label ordering and floor allocation. They remain nested. Missing-class studies remove the least-supported eligible original attack class, ties by canonical name. Insufficient benign/remaining attack support is reported as unsuccessful, without adding rows or changing the chosen class.

Quality, expertise, risk loss, search and FLTrust use the exact same trusted subview. The label vocabulary and local fitting rows are unchanged. Do not reuse full-panel calibration for reduced panels.

For clipping:

1. Prepare the clipping case; it reports missing threshold/calibration reviews.
2. Run `fit-experiment-clipping --config ... --prepared ...`. This fits the 95th percentile from accepted clean, unclipped FedAvg fitting pilots 101/102 and audits 103.
3. Explicitly review the threshold artifact and create a new binding containing its individual `clipping_review`.
4. Prepare again. It can now run clipped policy pilots.

For clipping, panel changes and risk-component removal:

```text
run-experiment --config ... --prepared ... --pilot-seed 101
run-experiment --config ... --prepared ... --pilot-seed 102
run-experiment --config ... --prepared ... --pilot-seed 103
calibrate-experiment --config ... --prepared ... --fit <101-completion> --fit <102-completion> --audit <103-completion>
```

Review the calibration/audit explicitly, add `calibration_review` to a new binding, and prepare again. Only clean fitting seeds determine anchors/thresholds; audit data never refits them. Clipping pilots follow clipped trajectories. Repeated attempts and mismatched policy scopes cannot be silently mixed.

## Single-case execution and resume

```text
run-experiment --config ... --prepared ...
run-experiment --config ... --prepared ... --resume <resume-NNNN.json>
```

Use clean cases first. Poisoned G cases require an applicable reviewed G clean run for the same method/intervention. Review an explained negative learning result with its limitations when justified; a software/data/coverage failure remains blocking.

Each method trains its own subsequent client updates. Initial model, accepted data, participation and attack randomness are matched. All methods have a full clean first round. Zero malicious fraction resolves to an empty-compromise clean plan; it is not an invalid zero Phase E attack setting.

Resume validates exact inputs, policies, implementation, model and runtime. Only committed rounds are resumed; interrupted rounds restart deterministically. Failed aggregation retains the previous model and state and produces a failed run, not a successful research result.

## Batch reviews

```text
review-experiments --config ... --manifest <decisions.json>
```

The manifest is a JSON array with an explicit `subject`, `disposition`, `rationale`, and optional `limitations` for each subject. Dispositions are acceptable, explained_negative, unresolved. Upstream D/E/F subjects additionally specify their phase `config` path.

The output `decisions.json` maps subjects to individual review completions. Bind those individual reviews to subsequent preparation. Batch review preserves existing phase review formats and acceptance checks; it does not infer scientific approval from execution success.

## Preflight, profiling and queue release

A prepared-case registry maps case IDs to preparation completion paths:

```text
preflight-experiments --config ... --matrix ... --bindings <prepared-registry.json>
```

The report distinguishes missing cases, stale sources, missing reviews, and mismatched methods. Cases with incompatible data/initialization/panel/schedule/attack inputs cannot advance as matched comparisons.

Profiling takes a JSON array of `{ "run": ".../completion.json", "round": 2 }` records:

```text
profile-experiments --config ... --matrix ... --bindings ... --measurements ...
```

Search profiling warms separately, starts a fresh cache, constructs actual aggregated models, performs trusted inference, and checks replay against the recorded search. Projections cover only compatible prepared workloads. They disclose linear training-size extrapolation, seed/cache variability, warmup, nested timing, storage and unmeasured preparation/retry costs. Referenced upstream training cost and artifact bytes are accounted separately without counting the same referenced attempt/file twice.

Review this profile explicitly before research queue launch. Fixture profiles cannot authorize production scaling. Any new policy, shape, budget, preparation binding, environment or matrix revision requires applicable profiling/review.

```text
run-experiments --config ... --matrix ... --bindings ... --cost-review ... --suite main
run-experiments --config ... --matrix ... --bindings ... --cost-review ... --suite main --recover --resumes <case-to-resume-marker.json>
```

One hidden local child process runs at a time. The ledger records state transitions and unique attempt logs. Completed evidence is revalidated before reuse. The scheduler never retries numerical failures automatically. An explicit resume registry is required for interrupted/failed attempts. A live scheduler or child blocks competing ownership; stale ownership requires `--recover`. Independent ready cases may continue while other cases remain blocked.

## Development reports and H handoff

A run registry maps case IDs to run completions. A review list contains individual G run-review paths.

```text
summarize-experiments --config ... --matrix ... --runs <run-registry.json>
validate-phase-g --config ... --matrix ... --summary ... --reviews <review-list.json> --test-report reports/generated/phase_g_tests.json
export-phase-h-handoff --config ... --acceptance ...
```

Reports retain initial, selected and last-round metrics separately. Selection remains maximum selection-validation macro-F1, then minimum FPR, then earliest round. Per-round diagnostics retain role labels, support, update/weight change, risk cohorts, attack coverage, memory and measured communication. Coordinate-wise methods have no fabricated scalar weight diagnostics.

Seed summaries and paired two-sided 95% Student-t intervals are development evidence conditional on the fixed global split. Missing pairs remain visible. Macro-F1 and benign FPR are both reported; increased FPR is not relabelled as improvement. No packet bootstrap or final-test scoring occurs.

Acceptance requires every declared case and its review. Unregistered capture folds or missing cases remain incomplete. `PASS_SCOPED` records the explicit scope; fixture success is not research completion. Even accepted Edge-IIoTset scope does not complete deferred Step 37. The handoff exports checkpoint eligibility and provenance only, without performing H's freeze or final evaluation.

## Artifacts and migration

Outputs live under `runs/phase_g/<matrix-id>/`. Immutable attempts contain `completion.json` published last or an explicit `failure.json`. `ledger.sqlite` and worker logs are operational records, not substitutes for verified scientific artifacts.

Shared policy changes update D/E/F source fingerprints. Rebuild affected evidence in dependency order and retain historical outputs. Real B/C feasibility and provenance requirements remain unchanged. The user-created per-phase pipeline folders are preserved; no Git staging, commits or ignore-policy changes are performed.
