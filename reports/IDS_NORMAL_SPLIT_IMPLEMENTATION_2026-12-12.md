# Normal training, validation and test split implementation

Prepared for Hamza on December 12, 2026.

## Result

The established split already implements the requested Normal training, validation and test separation. All ten included Normal recordings contribute observations to all five roles and retain the label Normal. No new allocation or preprocessing fit is required. Documentation now makes this explicit and treats complete-recording holdout as optional future research, not a missing baseline requirement.

| Normal recording | Training | Selection validation | Reserved test |
| --- | ---: | ---: | ---: |
| Distance | 643,226 | 85,298 | 169,731 |
| Flame_Sensor | 601,535 | 80,052 | 159,053 |
| Heart_Rate | 92,905 | 12,389 | 24,475 |
| IR_Receiver | 734,276 | 97,779 | 194,784 |
| Modbus | 89,347 | 11,908 | 23,691 |
| Soil_Moisture | 670,641 | 89,367 | 177,131 |
| Sound_Sensor | 849,936 | 112,935 | 224,984 |
| Temperature_and_Humidity | 886,323 | 123,728 | 255,230 |
| Water_Level | 1,290,000 | 171,410 | 341,066 |
| phValue | 419,362 | 55,877 | 111,342 |
| **Total** | **6,277,551** | **840,743** | **1,681,487** |

Local validation retains 1,569,388 Normal observations; trusted data retains 840,744. These follow the same established policy as attack classes. Selection validation chooses the checkpoint. Reserved test data is for final evaluation. Whole cleaned predictor groups stay together across all roles.

## Verification completed

The actual accepted manifest, split and preprocessing metadata passed these checks:

- Included Normal capture membership agrees with the manifest: ten recordings.
- Every Normal recording has positive training, selection-validation and test counts.
- Per-recording counts reconcile with Normal totals in every role.
- Source counts reconcile with role/class totals for all classes.
- The split SHA-256 matches the frozen preprocessing reference.
- Preprocessing records training-only fitting; its fitting count matches training membership totals.
- Accepted split metadata records zero unassigned rows and zero cleaned groups crossing roles.

The normal split verification is a local output at `reports/generated/ids_normal_split_verification_2026-12-12.json`. It is excluded from the source release.

These are small-artifact reconciliation checks, not a repeated full membership scan or an independent recheck of every observation identity. No software tests were added or rerun for these documentation changes.

## False-alarm evaluation

The existing evaluate-ids command evaluates the reserved test role. Its per-recording pass selects only test observations labeled Normal and writes normal_sources entries containing rows, false_positives and benign_fpr, alongside the overall benign_fpr.

A Normal observation predicted as any attack class counts as a false positive. Per-recording FPR is false_positives divided by rows. Overall FPR divides total false positives by total Normal test observations, rather than averaging recording rates without weighting.

After the selected checkpoint exists, run the documented evaluate-ids command. Acceptance requires all ten recordings in normal_sources, each row count matching the reserved-test column above, and overall Normal support totaling 1,681,487. Keep test results outside checkpoint selection and tuning.

## Execution dependency

At this implementation check, runs/ids/initial-mitm-v2 has no completed bundle.json or history.json. It contains partial training-array outputs and progress.json still reports RUNNING / preparing_arrays. An active Python worker was not confirmed. Progress metadata alone does not establish continuing training or completed array materialization.

Reserved-test evaluation remains blocked until a selected model bundle exists. No false-alarm numbers are claimed. This change did not launch a duplicate training attempt, alter the split or refit preprocessing. Baseline execution completion remains pending and must be established before evaluating.

## Updated records and retained limits

Worker check on December 12, 2026 at 02:05 PST: Get-Process found no visible python or pythonw workers. The run has no epoch history or completed model bundle. Its progress file still says RUNNING / preparing_arrays and was last modified at 00:17:09 PST. The captured console log is empty. No active training worker was found, so the recorded RUNNING status must be treated as stale. The available evidence does not establish why execution stopped. This check did not restart training or modify partial arrays.

- docs/ids_training.md now includes the ten-recording table, false-alarm definitions and execution dependency.
- EDGEIIOT_RAW_CSV_PIPELINE_MIGRATION_PLAN.md now makes the existing Normal split and optional nature of whole-recording holdout explicit.
- IDS_STEP_3_PREPROCESSING_REPORT_2026-12-12.md now distinguishes completed Normal splitting from optional future work and records the unverified worker status.

MITM selection-validation overlap, narrow ICMP support and Fingerprinting training diversity remain documented baseline limits. These do not remove the existing Normal validation/test split. No pipeline algorithm or frozen artifact changed.
