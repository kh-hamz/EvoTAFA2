# Remaining Phase G commit sequence

Based on local Git history and working tree on 2026-10-11. This updates the staging guidance in phase_g_commit_sequence.md. No files were staged or committed.

Already committed: `3ac0cc6` (experiment policies) and `86003ab` (matched cases and upstream configurations). Do not recommit their unchanged files.

## 1. Earlier-phase prerequisites

Message: `refactor: complete phase pipeline migration and provenance paths`

- `src/edgefl/pipelines/phaseB/*.py`
- `src/edgefl/pipelines/phaseC/*.py`
- `src/edgefl/pipelines/phaseD/*.py`
- Deleted old tracked `src/edgefl/pipelines/phase_b_*.py`, `phase_c_*.py`, `phase_d_*.py`. Stage both sides of the moves.
- `src/edgefl/cli.py`
- `src/edgefl/data/storage.py`
- `src/edgefl/client_data/storage.py`
- `src/edgefl/learning/storage.py`
- `src/edgefl/trust/storage.py`
- `src/edgefl/optimization/storage.py`
- `src/edgefl/schemas/phase_f.schema.json`
- `tests/test_phase_b.py`
- `tests/test_phase_c_pipeline.py`
- `tests/test_stabilization.py`
- Import-path hunks only in `tests/test_phase_d_pipeline.py` and `tests/test_phase_f_pipeline.py`. Use `git add -p`; keep trusted_repeats changes for commit 5.
- Outstanding earlier-phase docs: `docs/phase_b.md`, `docs/phase_c.md`, `docs/phase_d.md`, `docs/phase_d_acceptance.md`, `docs/phase_d_commit_sequence.md`.

## 2. Complete policy integration and matrix tests

Message: `feat: complete trust ablation controls and experiment matrix coverage`

- `src/edgefl/trust/aggregation.py`
- `src/edgefl/trust/calibration.py`
- `src/edgefl/trust/risk.py`
- `src/edgefl/trust/scoring.py`
- `tests/test_phase_g_matrix.py`
- `tests/test_phase_g_dependencies.py`
- `tests/test_phase_g_panels.py`

## 3. Execution and recovery services

Message: `feat: add verified experiment preparation execution and recovery`

- `src/edgefl/experiments/storage.py`
- `src/edgefl/experiments/preparation.py`
- `src/edgefl/experiments/sessions.py`
- `src/edgefl/experiments/ledger.py`
- `src/edgefl/experiments/runner.py`
- `src/edgefl/experiments/review.py`
- `tests/test_phase_g_runner.py`

## 4. Profiling, reporting and handoff

Message: `feat: add experiment profiling paired reports and scoped handoff`

- `src/edgefl/experiments/profiling.py`
- `src/edgefl/experiments/reporting.py`
- `src/edgefl/experiments/handoff.py`
- `tests/test_phase_g_reporting.py`

## 5. Pipelines and integration verification

Message: `feat: expose Phase G pipelines and integration verification`

- `src/edgefl/pipelines/phaseG/__init__.py`
- `src/edgefl/pipelines/phaseG/phase_g_cli.py`
- `src/edgefl/pipelines/phaseG/phase_g_compile.py`
- `src/edgefl/pipelines/phaseG/phase_g_prepare.py`
- `src/edgefl/pipelines/phaseG/phase_g_preflight.py`
- `src/edgefl/pipelines/phaseG/phase_g_run.py`
- `src/edgefl/pipelines/phaseG/phase_g_profile.py`
- `src/edgefl/pipelines/phaseG/phase_g_review.py`
- `src/edgefl/pipelines/phaseG/phase_g_summarize.py`
- `src/edgefl/pipelines/phaseG/phase_g_validate.py`
- `src/edgefl/pipelines/phaseG/phase_g_handoff.py`
- `tests/phase_g_fixtures.py`
- `tests/test_phase_g_pipeline.py`
- Remaining trusted_repeats fixture changes in `tests/test_phase_d_pipeline.py`, `tests/test_phase_e_pipeline.py`, `tests/test_phase_f_pipeline.py`.
- `scripts/check_phase_g.py`

G CLI/catalog registration is already tracked. The current CLI diff corrects the F import and belongs in commit 1.

## 6. Documentation

Message: `docs: document Phase G workflow gates and acceptance evidence`

- `Edge-IIoTset_FL_Final_Implementation_Roadmap.md`
- `README.md`
- `docs/architecture.md`
- `docs/development.md`
- `docs/interfaces.md`
- `docs/research_protocol.md`
- `docs/phase_g_implementation_plan.md`
- `docs/phase_g.md`
- `docs/phase_g_acceptance.md`
- `docs/phase_g_commit_sequence.md`
- `docs/phase_g_remaining_commits.md`

## Staging notes

- Use explicit paths, not `git add .`; review `git diff --cached` before each commit.
- New G documents need explicit `git add -f <path>` while `/docs/` remains ignored. Already tracked documents stage normally.
- Keep the `.gitignore` preference change separate. Exclude datasets, environments, caches and generated artifacts. Do not add the untracked `reports/` directory wholesale.
- These are logical commit boundaries. The already committed CLI references the still-untracked G adapter, so intermediate snapshots are not independently runnable or verified. The complete application is assembled at commit 5. If every commit must pass full integration, regroup commits 1-5 or separately review whether earlier local commits can safely be rewritten. No history rewriting is performed or requested here.
- Final assembled verification: 180 passing tests, including 161 current A-F results and the complete 19-test G rerun. This does not establish independent test results for intermediate commits.
- You can push all these local commits together; Git preserves each commit separately.
