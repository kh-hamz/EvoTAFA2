# Phase E poisoning, assessment and temporal weighting

The [current release contract](release_readiness.md) governs complete source distribution, supervised v2 software evidence, explicit CPU/CUDA profiles, typed lineage and verified v2 resume diagnostics.

Scope: roadmap Steps 18-23. See the [approved specification](phase_e_implementation_plan.md).
The software provides controlled simulation, not evidence that the current real dataset is ready
or that a defense is effective. NSGA-II is provided by the separate [Phase F pipelines](phase_f.md);
final-test evaluation remains later work.

Phase F compatibility: E's existing aggregation behavior is extracted into an overridable
factory, and scope validation is reusable without publishing a new acceptance attempt.
F rechecks underlying E reviews and current software evidence. A failed aggregator result
cannot advance reputation. Regenerate affected E artifacts after shared code changes.

## Architecture and access boundaries

| Package | Ownership |
|---|---|
| `attacks` | Deterministic simulator plans, immutable label overlays, delta attacks, truth-only diagnostic joins |
| `trust` | Original-label alignment, trusted scoring, risk calibration, reputation, scalar aggregation, lineage and reviews |
| `learning.federated` | Neutral federated session contract and Phase D baseline implementation |
| `learning.engine` | Shared training loop, role-tagged evaluation, selection and immutable checkpoints |
| `pipelines.phaseE.phase_e_*` | Independently callable stages, with lazy training imports |

Learning never imports attacks/trust. Phase E injects its session. Foundation ClientUpdate,
ClientAssessment, ScoringRequest, AggregationRequest and RoundResult fields remain unchanged.
Median and trimmed mean retain their non-scalar aggregation semantics.

Original attack labels come from verified Phase D `learning_rows.csv`; a SQLite index checks
complete unique alignment and agreement with saved task-label arrays. Training views remain
read-only. The scorer receives only trusted observations and original trusted labels. Attack
truth is joined after aggregation and is never an assessment input.

## Configuration and prerequisites

`configs/phase_e.json` references the unchanged Phase D training configuration. It owns attack,
calibration, expertise, reputation and weighting settings. Outputs cannot overlap sources,
code, or B/C/D output directories. Configuration and schema parsing are strict.

Every E stage traverses verified dependencies back to the source-verified C gate and complete,
reviewed D acceptance. Comparison runs require the D acceptance seed to match their seed and
use an accepted common initialization. Preparation and clean pilots use D acceptance for the
same prepared data; pilots create separately recorded deterministic MLP initializations for
development seeds 101/102/103. They inherit D training settings and are reviewed through the
calibration audit. No comparison seed is silently added to the D configuration.

Current real B/C artifacts still do not authorize model experiments. Synthetic test fixtures
exercise the gate mechanics without granting real-data acceptance.

## Commands

All commands require `--config configs/phase_e.json`. Artifact arguments point to immutable
completion files, except explicit test reports, rationale text files, and resume markers.
Use `.venv/Scripts/python.exe scripts/edgefl.py COMMAND --help` for exact syntax.

| Command | Additional arguments | Published evidence |
|---|---|---|
| `prepare-phase-e` | `--prepared`, `--phase-d-acceptance` | Aligned original-label metadata and training profiles |
| `plan-attacks` | `--metadata`, `--seed`, `--condition` | Fixed simulator plan and label coverage |
| `run-clean-pilot` | `--metadata`, `--phase-d-acceptance`, `--seed`; optional `--resume` | Clean FedAvg trajectory and raw risk observations |
| `calibrate-risk` | `--metadata`, two `--fit-pilot`, `--audit-pilot` | Frozen normalization plus independent audit |
| `review-phase-e` | `--subject`, `--disposition`, `--rationale-file`; `--limitations-file` for explained negatives | Explicit interpretation linked to exact evidence |
| `run-trust-federated` | `--metadata`, `--initialization`, `--phase-d-acceptance`, `--attack-plan`, `--calibration`, `--calibration-review`, `--method`, `--seed`; optional `--resume` | One controlled comparison run |
| `assess-round` | `--run`, `--round` | Reproduced assessment, without advancing state |
| `validate-phase-e` | `--metadata`, `--calibration`, `--calibration-review`, repeated `--review`, `--test-report`, `--seed` | Scoped acceptance and missing comparisons |

Run fitting pilots 101 and 102, then audit pilot 103. Calibration fitting does not use audit
observations. Review calibration before comparisons. Run clean comparisons before each
separate attack. Initial acceptance covers one scope and seed, all seven conditions and
FedAvg/adaptive/frozen. Full seed/scenario/baseline sweeps remain later work.

Methods: `fedavg`, `fedprox`, `median`, `trimmed_mean`, `fltrust`, `adaptive`, `frozen`.
Conditions: `clean`, `untargeted_label`, `targeted_label`, `sign_flip`, `update_scaling`,
`additive_noise`, `intermittent_sign`. Do not combine attacks implicitly.

## Numerical definitions

- Quality: trusted macro-F1 using the fixed task vocabulary and D's zero-division convention.
  Also record supported-class balanced accuracy, benign FPR, mean CE, class-balanced CE,
  parent loss difference, confusion and support. Missing benign FPR is null.
- Multiclass expertise: class F1, plus precision/recall. Binary expertise: attack-type detection
  recall, not attack identification. Shrink as `(n*client+50*parent)/(n+50)`; unsupported classes
  remain null. Expertise is diagnostic in E and available for later F use.
- Raw risk: positive log norm excess versus median peer norm (epsilon 1e-12), directional
  disagreement with the coordinate median, and positive class-balanced CE deterioration.
  References include valid peers and self; even medians use the midpoint. Require at least
  three valid updates. Zero median direction gives zero with an unavailable-reference flag;
  zero client with a nonzero median gives directional score one.
- Calibration: clean median maps to zero and p99 to one, clipped outside; linear quantiles.
  Coincident anchors give zero at/below the anchor within declared tolerance, one above.
  Composite risk is the equal mean, not a maliciousness probability.
- Diagnostic flags: strictly greater than fitting composite-risk p99. Independent audit reports
  round/client and available specialist/concentrated-label cohorts. Concentration means at
  least 80% in one original training label. Missing coverage remains explicit.
- Reputation: starts at 0.5. Valid observation gives `0.9*prior+0.1*(1-risk)`; invalid submission
  gives `0.9*prior`; absence leaves it unchanged. Current weights use prior reputation.
- Adaptive weights: normalize `registered_count * max(quality*(1-risk)*prior_reputation, 1e-6)`.
  Complete trust collapse becomes sample-proportional weighting. E has no F-style weight cap.
- Frozen weights: same formula in the full clean first round, then renormalize saved weights
  over valid participants. Invalid/incomplete first-round coverage fails.

## Attacks and matched execution

Select floor(fraction*clients) compromised identities, initially 20%. Reject a nonzero attack
selecting none. Label flips use floor(30%*eligible rows). Target the largest eligible original
attack class by aggregate training support, lexicographic ties. Fix selected observation IDs
and replacements across active rounds. No poisonable rows gives unsuccessful coverage.

Activation defaults to round 11. Sign flipping negates deltas; scaling multiplies by five;
noise adds a deterministic Gaussian direction with the honest delta norm. Intermittent sign
flipping alternates five active and five honest rounds. Zero deltas produce no effective noise.
Compromised, scheduled active and effective states are separately recorded.

Every matched method has full participation in clean round one, even under partial participation.
Later rounds use the common participation seed stream. Methods share plans and noise directions,
but train fresh updates from their own evolving parents.

## Diagnostics and failure handling

Each attempt has submission, assessment, aggregation, reputation and simulator records.
Inspect `failure.json` or `failed_round.json` first, then `assessment-NNNN.submissions.json`.
Label overlays and submitted deltas never overwrite originals.

Assessment timing distinguishes aggregation-required from passive baseline diagnostics. Reports
include scoring time, trusted model evaluation counts, full elapsed time and time excluding
passive scoring. FLTrust root-training cost stays separate. Passive scores never feed baselines.

Invalid client identity/count/shape/integrity is rejected and penalized after a successful round.
Trusted corruption, stale lineage and infrastructure errors stop execution. Too few valid clients
or aggregation failure retains the prior checkpoint. Reputation, frozen weights and simulator
coverage are checkpointed transactionally with the model.

Pilot and comparison resume require exact configuration, dependencies, applicable calibration/plan, initialization,
implementation and environment. Resume creates a new attempt; incomplete rounds restart from
the last published marker. A hash-verified round index preserves earlier assessment, reputation
and simulator artifacts across resume chains. Reassessment and calibration consume that index,
so resumed pilots and pre-resume rounds retain verified evidence without copying old artifacts.

## Verification and migration

Run `.venv/Scripts/python.exe scripts/check_phase_e.py` for A-E regressions. The generated
`reports/generated/phase_e_tests.json` binds implementation and regression sources; skipped required checks cannot
establish acceptance. No new dependency is needed; retain the Phase D training environment.

The session extraction changes D's implementation hash. Preserve historical D evidence and
regenerate affected D artifacts and current regression evidence before using them for E.
Never rewrite artifact fingerprints to bypass regeneration.

Software completion, real-data eligibility, scoped execution and defense effectiveness are separate.
See [acceptance evidence](phase_e_acceptance.md) for checks actually completed.
