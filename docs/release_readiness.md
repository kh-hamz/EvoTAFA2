# Source release and evidence contract

Current software contract: 2026-11-09. Historical phase acceptance documents retain their original dates and results. Current acceptance requires newly completed, source-bound evidence for the selected execution profile.

## Supported distribution

The supported D-G release is a complete source checkout containing application modules, schemas, configurations, scripts, tests, normative documents, `pyproject.toml` and dependency locks. An editable install uses this same checkout. Wheel-only model execution is unsupported and reports missing source resources clearly.

Follow the [README setup commands](../README.md#local-commands-powershell-from-this-folder). `requirements.lock` supports A-C. The D-G environment extends the training snapshot through `requirements-phase-f.lock`, including the recorded CUDA 12.8 build of Torch 2.10.0. A different platform or Torch build needs its own tested lock and platform validation.

```powershell
.\.venv\Scripts\python.exe scripts/check_source_release.py --index --report reports/generated/source_release.json
```

This checks an isolated export of the staged tree. `--revision <commit>` checks a committed revision. Its import/configuration/discovery checks and focused smoke tests establish source-distribution evidence. Full software acceptance is separate. Staged changes require a commit and publication before GitHub serves them.

## Software acceptance

```powershell
.\.venv\Scripts\python.exe scripts/check_phase_g.py --profile cpu
```

Choose `--profile cpu+cuda` when CUDA validation is required. CPU evidence explicitly excludes registered CUDA identities and cannot authorize CUDA training. Required cases must finish without skips.

The supervisor executes D, E, F and G subprocess groups, with D including A-C. Each cumulative report binds exact required/executed/passed/excluded identities, real child exit codes and final results, runner/test/source hashes, environment and profile. Missing or duplicate identities, skipped required cases, stale inputs, nonzero exits and absent final results block acceptance. A positive count alone is insufficient.

Canonical reports are `reports/generated/phase_*_tests.json`, using `phase-*.tests.v2`. Referenced child manifests, results and logs are under `reports/generated/test_runs/`. Transfer all referenced evidence with a completed lineage. Historical reports are retained by content hash. The expected count comes from the frozen revision's identity manifest; 107, 161 and 180 are historical counts.

Small learning fixtures explicitly mock the software-authority boundary in their own process. Their visibly synthetic one-test declarations are rejected by production. The real G subprocess integration requires genuine completed A-F reports. A separate post-suite operation consumes the genuinely completed G report and copied synthetic graph without those mocks, through acceptance and checkpoint export. It retains `research_completion=false`.

## Current artifact versions

| Contract | Current rule |
| --- | --- |
| B/C configurations and stages | Existing v2 data contracts; B remains ineligible for training. |
| C transformer | `phase-c.transformer.v3`, with `bounded_one_hot.tagged.v1` categories. |
| Predictor policy | `edgeiiot.predictors.v3`; literals, missing values and overflow buckets are distinct. |
| C label/feature manifests | Existing v2 contracts, bound to the new transformer and feature order. |
| D-G software evidence | `phase-*.tests.v2`, complete identity and subprocess evidence. |
| D-G resume markers | `phase-*.resume.v2`, with completed diagnostic references. |
| Diagnostic indexes | `phase-*.history-diagnostics.v1`, covering committed history rows. |
| G completions | Stage-specific typed dependencies, payloads and matching scope, independent of filenames. |

Integral JSON values such as `1` and `1.0` share a canonical integer representation before validation and hashing. Booleans retain their type, fractional counts fail integer validation, and non-finite values fail loading. Direct experiment records require native integer counts.

Run the appropriate producer stages to regenerate old artifacts under the frozen implementation. Replacing stored hashes or relabeling schemas does not establish current eligibility.

## Integrity and lifecycle rules

- Direct B APIs and the CLI verify registered sources before returning cached evidence. Each registry is rehashed once per operation. Independent commands verify afresh, including changes that preserve size and timestamp.
- B-G finalization is attempted once. Completed output stays immutable when later code raises. Publication failure leaves an incomplete attempt and requires a new attempt.
- Fingerprints bind relevant shared helpers/contracts, schemas, locks, protocol and launch/runner definitions. Generated outputs are excluded. Active configurations also have canonical identities.
- Verification memos belong to one operation, separated by workspace, phase, configuration and gate reference. Shared immutable parents can be reused within that operation. Workers and independent calls verify afresh.
- Checkpoints stay immutable. Post-save timing sidecars are bound in resume markers written afterward. Resumed rows must agree with saved checkpoint history and cannot overwrite already recorded timings.
- Scheduler ownership must be exclusive across processes. Live workers and ambiguous launch states block duplicate execution. Process-race checks are required before scaling.

Periodic diagnostics in the current Python 3.12 environment use normal Python-frame sampling. The remediation record preserves a native access violation during an earlier native timed dump and a later complete G run using the revised sampler. This qualifies the diagnostic method; it does not prove the cause of every historical termination.

## Documentation policy

`/docs/` remains ignored for future local notes. Current guides, protocols, phase plans, acceptance records and commit sequences are explicitly selected for version control. `git-staging-diagnosis.md` and `pipeline_reorganization_review.md` remain local diagnostic records, outside the normative release catalog. Versioning a document does not approve a capture-recovery proposal.

This guide governs current software versions and acceptance requirements. The [research protocol](research_protocol.md) and [roadmap](../Edge-IIoTset_FL_Final_Implementation_Roadmap.md) define scientific scope. Older phase counts and dated acceptance results are historical.

## Remaining data and VM gates

Software repairs do not convert saved real B failures into accepted data. Capture recovery needs its explicit forensic/policy review, followed by newly generated B/C artifacts for a defensible task/fold/scenario/seed scope. Model execution requires a current accepted real B scope and a fresh source-verified C training-ready PASS.

The first planned real scope is Protocol A, binary, strict features, ten near-IID clients, partition/training seed 11 and global split seed 42. Eligibility remains conditional on real benign-supported development/panel resources and existing group/support constraints. Whole-capture Protocol B needs independent benign support after holdout; recovering one benign capture alone does not establish that condition.

A VM handoff includes frozen source, every registered raw file and referenced artifact, software execution manifests, a selected guest OS/hypervisor/device route and tested installation recipe. Guest device tests, a real-data canary, resource measurements and interruption/resume checks precede long training. Recreate the guest environment.

Current FL clients and workers execute locally. Networked VM clients require the separate transport milestone. Real D/E/F learning, accepted G studies and H final evaluation remain separate research milestones.
