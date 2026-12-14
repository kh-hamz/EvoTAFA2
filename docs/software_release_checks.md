# Reproducible software release checks

Current contract as of 2026-11-09. This guide complements [release readiness](release_readiness.md).

## Supported commands

Use the complete source checkout with the training/search dependencies, then install the pinned development checker:

```powershell
python -m pip install -r requirements-dev.lock
python -u -X faulthandler scripts/check_release.py --profile cpu
```

The release command parses source, tests and scripts, enforces domain-to-pipeline import direction, checks installed dependencies, Ruff lint and formatting, documentation links, all default configurations, imports, CLI help, implementation fingerprints and a clean Git index export. It then runs the complete A-G supervised suite and the unmocked post-suite G acceptance/export smoke. Actual child exits and logs are retained under `reports/generated/release_checks/`; software execution manifests and reports are under `reports/generated/test_runs/`.

`--static-only` runs maintenance checks without authorizing training. `--skip-index-export` is permitted only in an already exported source tree without `.git`. An export must first have passed the index distribution check in its originating checkout.

The explicit CPU profile excludes only the five named CUDA identities from the required inventory. A CUDA training configuration needs `--profile cpu+cuda` on a CUDA-capable environment and a fresh successful report. Skips, partial suites, old reports and manually changed counts do not establish either profile.

Ruff is pinned to 0.14.4. E/F/I checks apply to all source, scripts and tests. The formatter uses 100 columns. E501 is excluded because long messages, SQL and serialized identities should not be split solely for a character count. Source bootstrap imports have narrow E402 annotations after their explicit source-path setup. All other enabled violations must be fixed. See the maintained [Ruff installation instructions](https://docs.astral.sh/ruff/installation/).

`.github/workflows/source-release.yml` runs the supported Windows CPU source route and uploads evidence even on failure. Configuration of this workflow does not establish that remote CI or a fresh VM installation has passed. The existing frozen dependency sets require independent installation validation in the chosen guest environment before real training.

## Scheduler ownership and recovery

The scheduler uses the native WindowsFileLock or UnixFileLock backend from the directly declared `filelock==3.32.3` training dependency. Soft-lock fallback is disabled. The `.native` lock file is persistent and must never be removed while another scheduler might run. Native-lock acquisition guards all ownership inspection, explicit recovery, metadata replacement and cleanup. See [filelock concepts](https://py-filelock.readthedocs.io/en/stable/concepts.html).

Owner metadata uses `phase-g.scheduler-owner.v2` with a generation token, process ID plus creation time, and an idle/launching/running state. The ledger records launching before process creation. Before spawning, the scheduler durably publishes a unique launch token. The actual CLI interpreter publishes a complete, exclusive `phase-g.worker-start.v1` handshake before running the command. This distinguishes the Windows virtual-environment launcher from the actual interpreter. The scheduler tracks both identities.

A live owner, launcher or worker blocks takeover. An inactive idle owner requires explicit recovery. An inactive launching/running owner can be recovered only when a valid matching handshake identifies stopped processes. Missing handshakes, legacy launch-gap metadata, malformed records and inaccessible process identities block recovery for investigation. A Popen failure known to have occurred before a process handle exists may cancel its launch record. No automatic numerical retry is introduced.

If an ambiguous launch blocks recovery, preserve the metadata, handshake directory, ledger and worker log. Establish through operating-system process inspection that the owner and every possible worker have stopped. Resolve the incident separately with an operator-reviewed recovery record before editing ownership metadata. Do not delete locks merely to make a queue start. These conservative blocks are intentional protection against duplicate training.

## Remaining research gates

Passing software checks closes software findings within the tested profile. It does not replace real-data B validation, C training-ready validation, D-F real execution and reviews, G accepted experiments, or guest environment validation. Follow the ordered milestones in the pre-VM readiness plan and preserve historical failures.
