# Phase E commit sequence

Create these commits in order. Paths below include both new and modified files; stage only the listed files for each commit. These groups use whole files and do not require selective hunk staging. You can create all seven commits locally and push them together while preserving their separate history.

## 1. Shared federated engine

Commit: `refactor: extract federated sessions from the learning engine`

```text
src/edgefl/learning/federated.py
src/edgefl/learning/engine.py
```

Establishes the shared round interface and preserves the Phase D baseline adapter before adding the Phase E session.

## 2. Phase E specification and configuration

Commit: `feat: add Phase E contracts configuration and label metadata`

```text
docs/phase_e_implementation_plan.md
configs/phase_e.json
src/edgefl/contracts/phase_e.py
src/edgefl/schemas/phase_e.schema.json
src/edgefl/trust/__init__.py
src/edgefl/trust/config.py
src/edgefl/trust/metadata.py
```

Defines the approved scope, configuration validation and original-label alignment used by later components.

## 3. Controlled poisoning

Commit: `feat: add controlled poisoning strategies and regression tests`

```text
src/edgefl/attacks/__init__.py
src/edgefl/attacks/plan.py
src/edgefl/attacks/strategies.py
src/edgefl/attacks/trainer.py
src/edgefl/attacks/diagnostics.py
tests/test_phase_e_attacks.py
```

Introduces attack planning, training adapters and simulator diagnostics. This precedes scoring because a scoring regression test also uses the diagnostics module.

## 4. Quality, expertise and risk

Commit: `feat: add client scoring and calibrated poisoning risk`

```text
src/edgefl/trust/scoring.py
src/edgefl/trust/risk.py
src/edgefl/trust/calibration.py
tests/test_phase_e_scoring.py
tests/test_phase_e_risk.py
```

Keeps quality and expertise calculations, risk calibration and their focused regression tests together.

## 5. Reputation and aggregation

Commit: `feat: add temporal reputation and trust weighted aggregation`

```text
src/edgefl/trust/reputation.py
src/edgefl/trust/aggregation.py
tests/test_phase_e_reputation.py
tests/test_phase_e_aggregation.py
```

Adds reputation transitions and adaptive/frozen weighting with their component tests.

## 6. Pipeline integration and acceptance checks

Commit: `feat: integrate Phase E pipelines resume and acceptance checks`

```text
src/edgefl/trust/session.py
src/edgefl/trust/storage.py
src/edgefl/trust/review.py
src/edgefl/pipelines/phaseE/phase_e_cli.py
src/edgefl/pipelines/phaseE/phase_e_prepare.py
src/edgefl/pipelines/phaseE/phase_e_attack_plan.py
src/edgefl/pipelines/phaseE/phase_e_pilot.py
src/edgefl/pipelines/phaseE/phase_e_calibrate.py
src/edgefl/pipelines/phaseE/phase_e_assess.py
src/edgefl/pipelines/phaseE/phase_e_federated.py
src/edgefl/pipelines/phaseE/phase_e_review.py
src/edgefl/pipelines/phaseE/phase_e_validate.py
src/edgefl/pipelines/catalog.py
src/edgefl/cli.py
tests/test_phase_a.py
tests/test_phase_c.py
tests/test_phase_e_pipeline.py
scripts/check_phase_e.py
```

Keep this integration group together: the session needs the earlier components; CLI registration needs its stage modules; catalogue changes need the updated A/C availability assertions. Storage fingerprints also reference the Phase E acceptance runner.

## 7. Documentation and recorded evidence

Commit: `docs: document Phase E workflows acceptance and migration`

```text
Edge-IIoTset_FL_Final_Implementation_Roadmap.md
README.md
docs/architecture.md
docs/development.md
docs/interfaces.md
docs/research_protocol.md
docs/phase_d.md
docs/phase_d_acceptance.md
docs/phase_e.md
docs/phase_e_acceptance.md
docs/phase_e_commit_sequence.md
```

Records the implemented architecture, commands, Phase D artifact migration, acceptance evidence and this commit sequence.

## Separate housekeeping change

The current `.gitignore` diff adds `/Agents.md`. It is independent of Phase E. Leave it unstaged during the seven commits above. If you intend to keep that change, commit it separately:

Commit: `chore: ignore local agent instructions`

```text
.gitignore
```

## Staging and verification notes

- Use explicit paths with `git add`, then inspect `git diff --cached --stat` and `git diff --cached` before each commit. Avoid `git add .` because it would combine the groups and unrelated changes.
- Keep datasets, virtual environments, generated reports, run artifacts and caches out of these commits. The tracked acceptance document records the evidence; generated outputs remain ignored.
- The previously recorded 134 passing tests apply to the assembled implementation. These intermediate commit boundaries have not each been checked out and tested independently.
- Complete the code sequence before generating new experiment artifacts because implementation fingerprints change as modules are introduced. The real-data B-to-C prerequisite still applies.
- No staging, commits or pushes were performed while preparing this guide.
