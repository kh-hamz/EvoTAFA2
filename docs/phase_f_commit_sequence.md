# Phase F commit sequence

Use the order below for the recently completed Phase F implementation. Paths are relative to the repository root and include both new and modified files. Each commit has one concise description.

## Prerequisite: finish the remaining Phase E commits

The inspected working tree still contains untracked Phase E attacks, trust modules, pipelines, tests, and `scripts/check_phase_e.py`. Complete those groups using [the Phase E sequence](phase_e_commit_sequence.md) before starting the Phase F sequence below.

The older E guide's whole-file staging advice no longer applies to shared files: their current contents include Phase F. Use selective staging for `src/edgefl/cli.py`, `src/edgefl/pipelines/catalog.py`, `tests/test_phase_a.py`, `tests/test_phase_c.py`, and shared documentation. The E commit must register only E and expect available phases A-E; the later F integration commit adds F and changes the assertions to A-F. Adjacent E/F changes may require editing a staging hunk with `git add -p`, rather than accepting the entire hunk.

Three E-owned files also contain F compatibility work: `src/edgefl/trust/session.py`, `src/edgefl/trust/review.py`, and `src/edgefl/pipelines/phaseE/phase_e_validate.py`. It is reasonable to commit their complete current versions with E integration, because they provide reusable extension and validation hooks without importing Phase F. If you do that, omit those already-committed files from commit 1 below. Otherwise, retain their F compatibility changes for commit 1. Do not manufacture an extra diff or duplicate commit for files already committed.

## 1. Shared session and acceptance compatibility

Commit: `refactor: support evolutionary aggregation and reusable acceptance checks`

```text
src/edgefl/learning/engine.py
src/edgefl/trust/session.py
src/edgefl/trust/review.py
src/edgefl/pipelines/phaseE/phase_e_validate.py
```

Stage the remaining compatibility changes only. This covers failed-aggregation rollback and diagnostics, the reusable aggregation factory, and acceptance-scope verification. Some E-owned files may already be covered by the prerequisite above.

## 2. Phase F configuration and dependencies

Commit: `feat: define Phase F contracts configuration and pinned dependencies`

```text
pyproject.toml
requirements-phase-f.lock
configs/phase_f.json
src/edgefl/contracts/phase_f.py
src/edgefl/schemas/phase_f.schema.json
src/edgefl/optimization/__init__.py
src/edgefl/optimization/config.py
docs/phase_f_implementation_plan.md
```

## 3. Chromosomes, initialization, and actual-model fitness

Commit: `feat: add chromosome repair initialization and model fitness evaluation`

```text
src/edgefl/optimization/chromosomes.py
src/edgefl/optimization/initialization.py
src/edgefl/optimization/fitness.py
tests/phase_f_fixtures.py
tests/test_phase_f_chromosomes.py
tests/test_phase_f_initialization.py
tests/test_phase_f_fitness.py
```

Keep these together because the shared initialization test fixture imports the fitness evaluator.

## 4. Evolutionary search and Pareto selection

Commit: `feat: integrate pymoo NSGA-II search and Pareto compromise selection`

```text
src/edgefl/optimization/pymoo_adapter.py
src/edgefl/optimization/selection.py
src/edgefl/optimization/diagnostics.py
tests/test_phase_f_pymoo.py
tests/test_phase_f_selection.py
```

## 5. Federated aggregation and resumable sessions

Commit: `feat: add evolutionary aggregation and resumable federated sessions`

```text
src/edgefl/optimization/aggregation.py
src/edgefl/optimization/session.py
```

## 6. Pipelines, provenance, and integration verification

Commit: `feat: expose Phase F execution replay profiling and acceptance pipelines`

```text
src/edgefl/optimization/storage.py
src/edgefl/optimization/replay.py
src/edgefl/optimization/review.py
src/edgefl/pipelines/phase_f_cli.py
src/edgefl/pipelines/phase_f_prepare.py
src/edgefl/pipelines/phase_f_optimize.py
src/edgefl/pipelines/phase_f_federated.py
src/edgefl/pipelines/phase_f_profile.py
src/edgefl/pipelines/phase_f_review.py
src/edgefl/pipelines/phase_f_validate.py
src/edgefl/cli.py
src/edgefl/pipelines/catalog.py
tests/test_phase_a.py
tests/test_phase_c.py
tests/test_phase_f_pipeline.py
scripts/check_phase_f.py
```

Keep this integration group together: public command registration needs the pipeline modules, availability tests need the matching catalog, and artifact fingerprints need the complete implementation and regression runner.

## 7. Documentation and acceptance evidence

Commit: `docs: document Phase F workflows verification and experiment boundaries`

```text
Edge-IIoTset_FL_Final_Implementation_Roadmap.md
README.md
docs/architecture.md
docs/development.md
docs/interfaces.md
docs/research_protocol.md
docs/phase_d.md
docs/phase_f.md
docs/phase_f_acceptance.md
docs/phase_f_commit_sequence.md
```

Stage remaining F-related documentation changes. `docs/phase_d_acceptance.md` currently also has changes; inspect and assign its Phase E migration evidence to the E documentation commit rather than automatically including it in F. Likewise, Phase E's guide and acceptance documentation belong with the earlier E documentation group.

## Staging notes

- Create these separate commits locally; one subsequent push can upload all of them while retaining separate commit history.
- Use explicit file paths. Inspect `git diff --cached` before each commit. Avoid `git add .`.
- The current `.gitignore` change adds `/docs/`. It is unrelated to F and differs from the historical housekeeping note in the E guide. Leave that change out of these feature commits. This guide does not change the ignore policy.
- New documentation is currently ignored. If you want the listed documents tracked while retaining that rule, explicitly use `git add -f` for those individual files, including `docs/phase_f_implementation_plan.md`, `docs/phase_f.md`, `docs/phase_f_acceptance.md`, and this guide. Existing tracked documentation can be staged normally. Do not force-add the entire documentation directory.
- Keep datasets, environments, generated reports, checkpoints, and caches out of the commits.
- The final assembled implementation passed 161 tests with zero failures, errors, or skips. Intermediate commit boundaries have not each been checked out and tested independently.
- Generate experiment artifacts after completing the code sequence because implementation fingerprints change as modules are added. The real-data B-to-C gate remains required.
- No staging, commits, or pushes were performed while preparing this sequence.
