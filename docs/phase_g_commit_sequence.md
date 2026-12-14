# Phase G commit sequence

First commit any outstanding A-F implementation and the existing pipeline-folder reorganization separately. Shared files contain earlier changes; stage the relevant hunks rather than combining unrelated work. No commits were made by the implementation workflow.

1. `docs: record the approved Phase G experiment specification`
   - `docs/phase_g_implementation_plan.md`
2. `feat: add explicit trust and search experiment policies`
   - `src/edgefl/optimization/policies.py`, `random_search.py`, and policy changes in chromosomes, initialization, fitness, selection, pymoo_adapter, aggregation and session.
   - `src/edgefl/trust/policies.py` and policy changes in risk, scoring, calibration, aggregation and session.
   - `tests/test_phase_g_policies.py` (together with its case/policy dependencies from commit 3 if staging whole files).
3. `feat: compile matched experiment cases and upstream configurations`
   - `configs/phase_g.json`, `src/edgefl/contracts/phase_g.py`, `src/edgefl/schemas/phase_g.schema.json`.
   - `src/edgefl/experiments/__init__.py`, `config.py`, `matrix.py`, `dependencies.py`, `policies.py`, `panels.py`.
   - Matrix, dependency and panel tests. Include the policy test here if its dependencies were not in commit 2.
4. `feat: add verified experiment preparation execution and recovery`
   - `src/edgefl/experiments/storage.py`, `preparation.py`, `sessions.py`, `ledger.py`, `runner.py`, `review.py`.
   - `tests/test_phase_g_runner.py`.
5. `feat: add experiment profiling development reports and handoff`
   - `src/edgefl/experiments/profiling.py`, `reporting.py`, `handoff.py`.
   - `tests/test_phase_g_reporting.py`.
6. `feat: expose Phase G pipelines and integration verification`
   - `src/edgefl/pipelines/phaseG/`, shared CLI/catalog G changes, A/C availability test updates.
   - `tests/phase_g_fixtures.py`, `tests/test_phase_g_pipeline.py`, `scripts/check_phase_g.py`.
7. `docs: document Phase G execution gates and acceptance evidence`
   - Phase G guide/acceptance/commit sequence; relevant README, roadmap, architecture, development, interfaces and research protocol changes.

Intermediate commit boundaries must be reviewed for imports and source-fingerprint dependencies. The final assembled regression result does not establish that each intermediate commit was independently tested. New files under ignored `docs/` require explicit individual force-add if retaining that ignore rule. Keep datasets, generated artifacts, environments and reports out of commits.
