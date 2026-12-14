# Phase E implementation specification

Scope: roadmap Steps 18-23 only. This document records the decisions approved before implementation.

## Boundaries and prerequisites

Implement controlled attacks, trusted quality/expertise, calibrated risk, temporal reputation,
and adaptive/frozen weighting. Reuse A-D contracts, verified data, preprocessing, initialization,
training and diagnostics. NSGA-II, evolutionary budgets, full experimental sweeps, external
datasets and final-test evaluation remain later work. Synthetic software acceptance does not
replace a fresh source-verified Phase C PASS and applicable reviewed Phase D acceptance.
Capture recovery is outside this change. Preserve historical evidence; shared learning edits
invalidate the Phase D implementation fingerprint and require regenerated affected artifacts.

## Confirmed research decisions

- Quality is trusted macro-F1 over the frozen task vocabulary; other metrics are diagnostics.
- Dedicated clean FedAvg pilots fit calibration with seeds 101 and 102 and audit it with 103.
  Use the inherited 100-round budget. Comparison seeds remain 11, 22, 33, 44, 55.
- Normalize each raw signal between its clean median and 99th percentile, clipped to [0,1].
- Every matched method uses all clients in clean round one. Frozen weighting requires valid
  first-round coverage of every registered client, then renormalizes those weights forever.
- Target the eligible original attack class with greatest aggregate local-training support,
  breaking ties lexicographically. Eligibility requires at least one poisonable client row.
- Freeze poisoned observation identities and replacement labels across active rounds.
- Intermittent sign flipping uses five active and five honest rounds from activation round 11.
- Initial compromise fraction is 0.20; label fraction 0.30; scaling factor 5; noise has the
  honest delta norm. Floor counts, reject a nonzero attack fraction selecting no clients.
- Expertise shrinks toward parent expertise with support scale 50. Reputation starts at 0.5,
  retains 0.9 of its previous value; weighting floors the combined trust factor at 1e-6.
- At least three valid clients are needed for peer risk; retain stronger baseline constraints.

## Architecture

- `attacks/`: immutable plans, pure attack strategies, training overlays/wrapper, truth-only diagnostics.
- `trust/`: configuration, original-label metadata, scoring, risk, calibration, reputation,
  aggregation, session orchestration, immutable storage, reviews.
- `learning/federated.py`: neutral session interface and unchanged Phase D baseline session.
- `contracts/phase_e.py`: versioned Phase E records, no changes to foundation record fields.
- `pipelines/phaseE/phase_e_*.py`: separate prepare, attack-plan, pilot, calibration, reassessment,
  federated execution, review, validation and lazy CLI entry points.
- `configs/phase_e.json`, `schemas/phase_e.schema.json`: strict E settings referencing D config.
- Dedicated tests by attacks/scoring/risk/reputation/aggregation/pipelines and a full A-E runner.

The common engine owns evaluation, checkpoint selection and publication; sessions own rounds
and checkpointable state. Learning never imports attacks/trust. Defense requests never contain
compromised identities, attack flags, honest counterfactual updates or final-test references.
Use existing ClientTrainer/ClientScorer/Aggregator contracts through composition.

## Attack and metadata behavior

Derive purpose-separated deterministic randomness from the existing poisoning stream without
changing foundation seeds. Plans do not depend on the comparison method. Read verified
`learning_rows.csv` to align original labels, observation IDs and task labels with existing arrays.
Validate unique, complete row coverage and label agreement. Expose training metadata only to
the attack wrapper and trusted metadata only to scoring. Never refit or overwrite arrays.

Untargeted flips select floor(0.3*n) training rows and assign different valid task labels.
Targeted flips select floor(0.3*n_target) rows and map them to Normal. Log clients without target
support and mark zero-effective-coverage conditions unsuccessful. Delta attacks negate,
multiply by five, or add norm-matched Gaussian noise. Zero honest norm gives zero noise.
Persist transformed submissions separately. Log compromised, scheduled-active and effective
states separately. Each method trains from its own parent; do not reuse diverged updates.

## Trusted scoring and risk

Evaluate parent once and submitted models sequentially on the same trusted panel. Record
macro-F1, supported-class balanced accuracy, benign FPR, mean CE, parent loss difference,
class-balanced CE, confusion and supports. Missing benign FPR is null. Use D's fixed-vocabulary
macro-F1 convention. Multiclass expertise is class F1 (also report precision/recall); binary
expertise is detection recall for each original attack type. Shrink as (n*client + 50*parent)/(n+50).
Unsupported expertise is null, not zero. Expertise is not an E aggregation factor.

Raw signals are positive log norm excess versus median peer norm (epsilon 1e-12),
(1-cosine(delta, coordinate median))/2, and positive class-balanced CE deterioration.
Use Float64 reductions and true even-count medians. Zero median direction gives zero with an
unavailable-reference flag; zero client with nonzero median gives one. Require three valid clients.
Normalize with fitted median/99th-percentile anchors and linear-interpolation quantiles.
Coincident anchors within 1e-12*max(1,abs(lo),abs(hi)) give zero up to lo+tolerance, one above.
Average the three bounded signals equally. Risk is not a maliciousness probability.

Fit only clean pilots 101/102; audit 103 without refitting. Bind calibration to concrete data,
partition, trusted panel, labels, model, training/participation settings and implementation.
Freeze diagnostic flag threshold at fitting composite-risk p99; flag strictly greater values.
Report honest-client, specialist and concentrated-label (dominant original class >=80%) cohorts.
Missing specialist coverage is explicit. Review numerical correctness separately from efficacy.

## Reputation, weighting and transactions

Validate expected client/round/parent, compatibility, registered count, artifact integrity,
parameter keys/shapes/dtypes and finite reconstructed state. Reject client faults; stop on
trusted-input, configuration and infrastructure failures. Never penalize an identity supplied
by an invalid payload instead of its expected submission slot.

Snapshot prior reputation. Valid updates: next=0.9*prior+0.1*(1-risk); invalid submissions:
next=0.9*prior; absent clients unchanged. Record last submitted/valid rounds and staleness.
Commit proposed reputation only with a successful model checkpoint, never on a failed round.

Adaptive scores are n_i*max(Q_i*(1-R_i)*prior_i,1e-6), normalized over valid participants.
Counts are server-registered. Total score collapse becomes count-proportional weighting.
Frozen weights use the same first-round formula and remain fixed afterward. No Phase F cap.
Baseline aggregation requests remain assessment-free. Passive diagnostic trusted access and
costs are disclosed separately from the method's native computation.

## Pipeline and artifact flow

prepare-phase-e -> plan-attacks / run-clean-pilot -> calibrate-risk -> review-phase-e ->
run-trust-federated -> review-phase-e -> validate-phase-e. assess-round independently reproduces
a recorded round without changing a run or reputation. Every model command checks current C/D
lineage. No bypass flag. Immutable unique attempts publish completion last and failure records
on interruption. Resume binds model/session state, calibration, plan, metadata, participation,
environment, initialization, config, implementation and input hashes; restart incomplete rounds.

## Implementation and verification sequence

1. Contracts/config/docs; reject invalid values, references and output paths.
2. Shared session extraction; preserve D numerical behavior and exact resume on fixed fixtures.
3. Metadata/attacks; deterministic perturbations and immutable original data.
4. Trusted metrics/expertise; independent hand-calculated expectations and missing support.
5. Raw risk/calibration; medians, zero vectors, degenerate anchors, clean audit and lineage.
6. Reputation/weighting; prior timing, invalid/absent distinctions, floor, frozen partial coverage.
7. CLI/pipelines/checkpoints/reviews; all attacks, binary/multiclass and baseline interoperability.
8. Full A-E regressions with current implementation-bound evidence; scoped real-data acceptance.

Required tests include source/calibration tampering, simulator-truth independence, forbidden
roles, CPU and applicable CUDA resume, failed-round rollback, unknown versions and lazy imports.
Real acceptance requires reviewed clean calibration and matched clean plus each attack condition
for FedAvg/adaptive/frozen within the claimed scope. Begin with one comparison seed; full seed
and scenario sweeps belong later. Report binary/multiclass and software/data/research status
separately. Passing execution is not a convergence or poisoning-resistance claim.
