# Phase G approved implementation specification

Scope: roadmap Steps 32-35 and preparation for Step 36. Step 36 locked capture scoring belongs to H. Step 37 CICIoT2023 replication is explicitly deferred. Software acceptance, real-data experiment completion, and whole-roadmap completion are separate outcomes.

## Confirmed decisions

- Edge-IIoTset, strict features primary, base-feature comparison as an ablation.
- Sequential isolated local processes; persistent queue and committed-round resume.
- Global split seed 42; client partitions, local splits and training vary with matched seeds 11, 22, 33, 44, 55. Fit preprocessing separately on the actual local training membership.
- Preserve source-verified B/C gates and applicable D/E/F acceptance. E's full 21-run set is not replaced by a smaller implicit gate.
- Human-reviewed batches bind exact artifacts; numerical failures cannot be approved away.
- Full-scale launch requires actual representative real-data profiles and an explicit cost review. Never automatically reduce budgets.
- Remove direct current risk separately from historical risk-based reputation.
- Shared clipping threshold is the linear 95th percentile of clean FedAvg submitted-delta L2 norms from fitting seeds 101/102; audit on 103.

## Main matrix

Eight methods: FedAvg, FedProx, median, trimmed mean, FLTrust, adaptive weighting, frozen weighting, NSGA-II. Both binary and multiclass; five matched seeds.

Clean comparisons cover near-IID, alpha 0.5, alpha 0.1, specialist: 320 cases. All six existing attacks cover alpha 0.5 and 20% compromised clients: 480 cases. The 800 comparison cases exclude prerequisite runs, pilots, sensitivity, ablations and capture folds.

Defaults remain ten clients, participation 1, one local epoch, 100 rounds, Adam 0.001, batch 256, MLP [128,64], FedProx 0.01, trim fraction 0.2 and FLTrust root epoch 1. Label fraction 0.3, activation round 11, scale 5 and intermittent five-on/five-off. First round is clean with full participation. NSGA-II uses population 24, eight offspring generations, cap 0.5 and 216 requests. Reputation starts 0.5 with retention 0.9.

## Study definitions

Ablations use both tasks, five seeds and clean/targeted-label/update-scaling at alpha 0.5:

1. No reputation: neutral factor, no decision-state updates, no historical objective.
2. No direct risk: remove risk objective and adaptive-seed risk factor; keep historical reputation.
3. No expertise seed.
4. Uniform plus random initialization only, without prior-weight warm starts.
5. Remove magnitude, direction or loss separately; average remaining calibrated components and refit the combined-risk flag threshold from clean fitting observations.
6. Remove each of four objectives separately from ranking, crowding, compromise and tie-breaking. Preserve the named diagnostic vector and explicit mask.
7. Capped fixed-coefficient adaptive replacement, preserving the reference constraint.
8. Random search with identical seed policy, evaluator, constraint and request budget; use pymoo sorting and the same compromise rule.
9. Base versus strict features across eight methods.
10. Ordinary-simplex cap 1 versus cap 0.5.
11. Shared clipping across eight methods, preserving raw and clipped delta references.

Sensitivity uses NSGA-II, FedAvg and adaptive weighting. Both tasks and five seeds apply. One factor changes at a time:

| Factor | Values | Conditions |
| --- | --- | --- |
| Malicious fraction | 0,.1,.2,.3,.4 | targeted label, scaling; zero resolves to clean |
| Label fraction | .1,.3,.5 | targeted label |
| Scale | 2,5,10 | scaling |
| Clients | 10,20,50 | clean, targeted label, scaling |
| Participation | .5,1 | clean, targeted label, scaling |
| Local epochs | 1,3,5 | clean, targeted label, scaling |
| Retention | .5,.9,.99 | clean, targeted label, scaling, intermittent sign; affected methods only |
| Trusted panel | .25,.5,1 | clean, targeted label, scaling |
| Population | 12,24,48 | clean, targeted label, scaling; NSGA-II only |
| Generations | 4,8,16 | clean, targeted label, scaling; NSGA-II only |
| Partition | near-IID,.5,.1,specialist | clean, targeted label, scaling |
| Onset | 11,51 | targeted label, scaling, intermittent sign |

Report honest specialist flags/influence and intermittent recovery. Missing-class sensitivity removes the least-supported original attack class present in both training and trusted data, ties by canonical name. Preserve benign and remaining attack support or report an unsuccessful configuration.

Panel subsets use deterministic observation-ID priorities within original-label strata, floor(fraction*n), and nested quarter/half/full membership. Scoring, fitness and FLTrust consume exactly that resource. Model vocabulary is unchanged; calibration is panel-specific. No trusted data fits preprocessing.

Clipping is applied after poisoning and finite validation, before scoring and aggregation. Threshold fitting uses unclipped clean pilots; risk fitting/audit uses clipped clean trajectories. Invalid thresholds have no fallback.

## Architecture and interfaces

`experiments` owns strict config, immutable cases, matrix compilation, dependencies, preparation, panels, policies, session composition, process runner, SQLite ledger, provenance, profiling, review, reporting and H handoff. Existing learning engine and A-F numerical services remain shared. Policy dataclasses live in their domain modules, so earlier phases do not import the scheduler. NSGA-II and random search share the evaluator and selection machinery.

Commands: compile-experiments, prepare-experiment, preflight-experiments, run-experiment, run-experiments, profile-experiments, review-experiments, summarize-experiments, validate-phase-g, export-phase-h-handoff. Individual cases must be independently debuggable. Calibration/panel/clipping prerequisites are explicit, source-verified artifacts.

Outputs under runs/phase_g/<matrix-id>: frozen specification, cases and dependencies, generated configs, ledger.sqlite, prepared inputs, immutable attempt directories, profiles, reviews, summaries and handoff. No default A-F config is rewritten. Dataset bytes, policies, environment and artifact hashes bind execution and resume. Operational ledger state alone is not scientific evidence.

## Execution and acceptance

Order: component tests; fixture learning; accepted clean real baselines; required E evidence; clean F integration; targeted attack integration; reviewed matrix release. Preserve failures and stop dependent work. No automatic numerical retries, no budget adaptation, and no reuse of diverging methods' later-round deltas.

Profile the actual model path, separate warmup, show training/scoring/search/evaluation/storage and all dependency costs. Do not double count nested timers. Fixture profiles cannot release production scaling.

Reports distinguish roles and selected versus last checkpoint. Selection remains max validation macro-F1, then min FPR, then earliest round. Report both endpoints, support, attack coverage, update magnitude, weight variation, specialist flags, runtime, memory and bytes. Scalar-weight diagnostics for coordinate-wise methods are unavailable, not fabricated.

Development statistics retain individual seeds, sample standard deviation, paired differences and two-sided 95% Student-t intervals. Missing pairs remain visible. These intervals include partition/training variation conditional on the fixed global split. No packet bootstrap or final-test scoring.

Prepare binary Protocol B folds at alpha .5 for all eight clean methods and five seeds, rebuilding fold-specific training artifacts. Export checkpoint eligibility, hashes and selection rationale only. No multiclass B or CIC stubs are added.

Tests cover deterministic 800-case compilation, prerequisites, matched inputs, policy isolation, masked ties, capped/uncapped repair, random budgets, panel binding, clipping order/calibration, process ownership/recovery, failed-source/review rejection, known-answer statistics, CPU/CUDA fixtures and complete A-F regression. Real-data completion remains blocked until its applicable evidence exists. Search exhaustion is not proof of mathematical impossibility.
