# Phase F implementation specification

Scope: roadmap Steps 24-31. This records the approved planning decisions and implementation boundaries.

## Confirmed decisions

- Use pymoo 0.6.2's integrated NSGA-II, not a second local evolutionary algorithm.
- Give every supported class equal influence in expertise-informed initialization.
- Select the Pareto compromise against the fixed ideal [0,0,0,0], using fixed [0,1] objective scales.
- Preserve source-verified B/C readiness, reviewed D evidence, frozen calibration and full scoped E acceptance.
- Separate software completion, scoped real-data execution and readiness to scale Phase G.
- Do not implement experiment sweeps, ablations, external datasets, final evaluation, deployment or B/C capture recovery.

## Architecture

The optimization domain owns config, chromosomes, initialization, fitness, pymoo adapters,
selection, aggregation, session state, diagnostics, replay, storage and review. Phase F contracts
and its JSON schema remain separate from unchanged foundation record fields. Each CLI stage
has a separate pipeline module. Learning has no imports from optimization.

CandidateEvaluator receives only compatible updates, assessments, a trusted resource and
registered counts. It cannot consume selection validation, final-test data or simulator truth.
NSGA2Aggregator implements the existing Aggregator contract. EvolutionSession extends
TrustSession through one aggregator factory hook and checkpoint state composition.
Pure numerical functions remain functions; no generic plugin framework is introduced.

## Research and numerical contract

Chromosomes use Float64 with lexicographically ordered client IDs. Nonnegative weights sum
to one with numerical tolerance 1e-12 and cap 0.5 for at least two clients, or one for a singleton.
Repair is deterministic Euclidean bounded-simplex projection. Empty/nonfinite vectors fail.
Exact weight identities normalize signed zero and exclude paths, timestamps and run IDs.

Production scoring requires at least three valid clients, preserving Phase E peer-risk support.
Singleton/pair feasibility is tested as a primitive, not used to fabricate production risk.

Population seeds, in priority order: registered-count FedAvg, uniform, existing adaptive
weighting, expertise, previous solution when available, and Dirichlet(1,...,1) random weights.
Repair/deduplicate/refill deterministically. Preserve multiple origins for coinciding seeds.
Refill exhaustion is unsuccessful search, not proof of mathematical infeasibility.

Expertise: normalize each supported class's already-shrunk scores across clients, then average
class distributions equally. A supported all-zero column contributes uniform shares.
Unsupported classes are omitted, not assigned zero expertise. No supported classes gives a
labeled uniform fallback. Reject inconsistent support from the common panel. Binary uses
original attack types; multiclass uses all supported task classes including Normal.

Warm starts retain returning client weights, initialize new clients with their current registered
count share, drop absent clients, normalize and repair. Zero retained mass becomes count weights.

Fitness minimizes actual aggregated-model classification error and benign FPR, weighted current
risk and weighted historical unreliability. Construct parent plus weighted deltas with Float64
accumulation and model-dtype output. Use the same construction for evaluation and publication.
The panel, class vocabulary and evaluation mode remain fixed. Missing benign support blocks
search. Existing fixed-vocabulary macro-F1 conventions remain unchanged.

Load parent/deltas once per round. Evaluate sequentially with a reusable model. Cache exact
candidates only within the same immutable round context, including numerical failures.
Persist failed objectives as null with reasons. Infrastructure/configuration/integrity failures
stop execution instead of masquerading as ordinary candidate failures.

## pymoo contract

- Population 24, 24 offspring, eight offspring generations, nine evaluation batches.
- Successful default budget: 216 candidate requests; actual model evaluations can be lower.
- Rank-first then crowding binary tournament, with seeded library tie handling.
- SBX: pair probability 0.9, variable probability 0.5, eta 20, exchange 1.0, swap 0.5.
- Polynomial mutation: individual probability 1.0, per-gene probability 1/client count,
  eta 20, no forced mutation.
- Standard RankAndCrowding with cd, parent-plus-offspring elitist survival.
- Explicit generation budget, no convergence-based termination.
- Exact duplicate adapter and deterministic random refill after library mating shortfalls.
- At most 100*population random refill attempts; no silent population reduction.
- Independent per-round evolution RNG; no global NumPy reseeding.
- No live-library-object pickle or mid-generation resume.

Use four finite internal penalty values plus positive constraint violation only at the library
adapter for invalid candidates. Persist no invented favorable fitness and exclude invalid
candidates from final selection.

## Compromise, transactions and resume

Select from the final surviving feasible non-dominated front by sqrt(sum(objective^2)/4).
Tie order: classification error, benign FPR, stable candidate identity.
Save the full final front and the rationale. Do not normalize using observed front ranges.

No feasible result retains the parent and explicitly fails the round. No reputation/warm-start
state is committed. The shared engine must recognize RoundResult.failure_reason before
successful checkpoint/selection accounting. Successful selection uses prior reputation;
subsequent reputation transitions retain E's existing formulas.

Resume from completed round boundaries. Restart an interrupted round with the same parent,
client/attack/minibatch/evolution seeds. Save E state, prior selected weights, search runtime
identity and a hash-verified search index alongside E's assessment/simulator/reputation index.
Retain inherited artifacts through repeated and already-completed resume chains.

## Pipelines

1. prepare-phase-f: revalidate scoped E acceptance and matching D initialization.
2. optimize-round: reproduce search on a committed E/F round without advancing state.
3. run-evolution-federated: execute one scoped nsga2 run and optional boundary resume.
4. profile-search: warm up separately, then rerun actual model search with an empty cache.
5. review-phase-f: explicit acceptable/explained_negative/unresolved disposition.
6. validate-phase-f: current tests, reviewed clean run and its reviewed actual profile.

All model entrypoints preserve the verified B/C gate. No bypass flags exist.
Full E scope is recomputed from its underlying reviews and current test evidence.

## Diagnostics and profiling

Record candidate requests, cache hits, actual inference attempts, pre-inference failures,
invalid requests, duplicate rejections and refill attempts separately. Save generation
membership/rank/crowding, unique evaluations, candidate weights, correlations and final front.
Undefined correlations are null with reasons. Infinite boundary crowding is a JSON flag.

Profile the real aggregation/inference path. Separate warm-up, setup, candidate construction,
inference, evolutionary overhead and selected checkpoint work. Synchronize CUDA timers.
Report sampled peak process RSS with interval, CUDA allocated/reserved peaks, environment,
panel/model/client dimensions and configuration. Nested timers are not additive.

Projection takes explicit run/round counts and reports search-only and estimated end-to-end
costs with assumptions and omitted costs. It does not execute a matrix or extrapolate measured
evidence to other workloads without declaring assumptions. Fixture profiles cannot satisfy the
real-data prerequisite for Phase G scaling.

## Verification and rollout

Implement in order: config/dependencies; shared hooks; chromosomes/initialization; fitness;
pymoo/selection; aggregation/session/storage; pipelines; full regression and documentation.

Use independent expected projection/front/metric cases, support and forbidden-role tests,
actual-model versus client-score-average differences, exact cache/budget checks, failed-round
transactions, lineage tampering, clean/poisoned and partial-participation fixtures, resume,
binary/multiclass and applicable CUDA tests. Preserve all A-E regressions.

Shared code changes invalidate affected D/E fingerprints. Preserve historical artifacts and
regenerate changed dependencies and test evidence, never relabel old acceptance.
Correctly measured negative results are acceptable research outcomes.

## Sources

- [pymoo NSGA-II](https://pymoo.org/algorithms/moo/nsga2.html)
- [Object-oriented execution](https://pymoo.org/algorithms/usage.html)
- [Pinned 0.6.2 release](https://pypi.org/project/pymoo/0.6.2/)
