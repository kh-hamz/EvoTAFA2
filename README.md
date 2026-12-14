# Edge-IIoTset FL Research

Initial global model training uses the profile-driven raw CSV route documented in [IDS training](docs/ids_training.md). The source manifest includes ten Normal recordings and thirteen attack recordings, with Vulnerability Scanner excluded. CSV preparation is manual. Use validate-ids-manifest, validate-ids-preparation, split-ids-data, fit-ids-preprocessing, train-ids, and evaluate-ids for this route.

The public centralized entry point is `train-ids --split <path/to/split.json> --config configs/ids_training.json --output <new-directory>`. It consumes frozen preprocessing for that split. The active prepared dataset is MITM-v2. See the [checked artifact paths and execution status](docs/ids_training.md#current-checked-artifacts) before starting a run. The retired `train-centralized` command returns migration guidance. Archived selected-DNN results remain historical evidence. Legacy federation continues to use its existing internal executors and checked artifacts.

The [current source release and evidence contract](docs/release_readiness.md) defines supported packaging, software profiles, artifact versions and remaining data/VM gates. Earlier phase acceptance counts are historical.

See [Phase B/C v2 stabilization](docs/phase_bc_stabilization.md) for current configuration and interface
changes. Client assignment now requires an explicit task; historical completions cannot authorize training.

Phase A provides the research contracts and reproducibility foundation.
Phase B implements source registration, streaming audits, provenance and capture
verification, isolated groups, both global split protocols, trusted panels, and
the final dataset gate. Phase C implements group-preserving client assignment,
client-local validation, frozen training-only preprocessing, and the pretraining gate.
Phase D implements clean centralized and federated baselines, diagnostics, resume and
learning review. The historical Phase D route requires the B-to-C gate. The initial global model uses the standalone IDS preparation contract.
Phase E implements controlled attacks, trusted quality/expertise, calibrated risk, temporal
reputation, and fixed adaptive/frozen weighting. Phase F adds pymoo NSGA-II aggregation,
actual-model fitness, search replay and profiling. Phase G adds compiled experiment matrices,
isolated execution, ablations, sensitivity studies, development reporting and checkpoint eligibility.
Phase H final evaluation remains planned; CICIoT2023 replication is explicitly deferred.

Read [Phase B architecture and commands](docs/phase_b.md) for execution and debugging.
Read [Phase C architecture and commands](docs/phase_c.md) for client-data execution.
Read [Phase D pipelines](docs/phase_d.md) and [acceptance evidence](docs/phase_d_acceptance.md) for learning execution and its current limits.
Read [Phase E pipelines](docs/phase_e.md) for trust execution, configuration and acceptance boundaries.
Read [Phase F pipelines](docs/phase_f.md) and [acceptance](docs/phase_f_acceptance.md) for evolutionary aggregation.
Read [Phase G pipelines](docs/phase_g.md) and [acceptance](docs/phase_g_acceptance.md) for experiment orchestration and its evidence limits.

## Start here

1. Read [Research protocol](docs/research_protocol.md) for hypotheses and claim boundaries.
2. Read [Architecture](docs/architecture.md) for folder ownership and stage boundaries.
3. Read [Interfaces](docs/interfaces.md) for data access and compatibility contracts.
4. Follow [Development workflow](docs/development.md) for setup, checks, and the next stage.
5. Review [Phase A acceptance](docs/phase_a_acceptance.md) for what is complete and deferred.
6. Review [Phase C acceptance](docs/phase_c_acceptance.md) for tests and the real-data block.
7. Read [Phase D readiness refinements](docs/phase_d_readiness_refinement_plan.md) for comparison ownership, clean-learning evidence, diagnostics, and profiling prerequisites.

The [final roadmap](Edge-IIoTset_FL_Final_Implementation_Roadmap.md) governs the full project.
It supersedes the older start/workflow documents where they conflict.

## Local commands (PowerShell, from this folder)

The supported release is a complete source checkout containing `src`, schemas,
`configs`, `scripts`, `tests`, normative documents and the dependency locks.
Model execution checks for those resources and reports a configuration error if
the checkout is incomplete. Wheel-only distribution remains unsupported.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.lock
    .\.venv\Scripts\python.exe scripts/edgefl.py validate-config
    .\.venv\Scripts\python.exe scripts/edgefl.py pipelines
    .\.venv\Scripts\python.exe scripts/check_phase_c.py
    .\.venv\Scripts\python.exe scripts/edgefl.py init-run --seed 11

`requirements.lock` supports the A-C foundation/data path. The current D-G
training lock records the CUDA 12.8 build of PyTorch 2.10.0. For a matching
Windows/Linux environment, install the locked Torch build from its
[official CUDA wheel index](https://pytorch.org/get-started/previous-versions/#v2100),
then install the remaining locked dependencies:

    .\.venv\Scripts\python.exe -m pip install torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python.exe -m pip install -r requirements-phase-f.lock
    .\.venv\Scripts\python.exe scripts/check_phase_g.py --profile cpu

Use `--profile cpu+cuda` when CUDA tests are required and the device is available.
The CPU profile records its CUDA exclusions and cannot authorize CUDA training.
A different guest OS, Python ABI or Torch build needs its own tested environment
lock and guest checks before long training. Do not silently replace the locked
CUDA build when preparing a CPU-only guest environment.

The project-local environment was created during Phase A setup. Recreating it is
necessary only on a fresh checkout or when rebuilding the environment.
An editable installation is optional; the script launcher works directly from src.
An editable installation still requires the complete source checkout. Transfer
that checkout and all referenced data/evidence files to a VM, then recreate and
validate its environment there.
For other working directories, pass --workspace with the project folder before the subcommand.

## What a foundation run means

A new directory under runs contains the exact configuration, protocol fingerprint,
source snapshot, environment, seed namespaces, metadata, and event log.
Dataset hashes are explicitly pending Phase B; eligible_for_training is false.
These records are setup evidence, not experimental results or pretraining approval.

Archive files and the three existing planning documents are preserved.
Generated data and model files are excluded from version control; source, schemas,
protocols, tests, and the dependency lock should be versioned.
