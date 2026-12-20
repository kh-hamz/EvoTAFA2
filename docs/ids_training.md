# Initial global IDS model

The active dataset is edgeiiot-raw-csv-v2-mitm-repaired. Its 23 recordings include ten Normal sources and thirteen attack labels. The scanner exclusion is documented in the manifest. The model uses the existing 128/64 MLP with 14 output classes.

The public initial-model command is `train-ids`. It requires `--split` pointing to a completed `split.json` and `--output` pointing to a new directory. Its default configuration is `configs/ids_training.json`. Frozen preprocessing must already exist beside the split or be supplied with `--preprocessing`. Missing or invalid inputs produce an error. The retired `train-centralized` command returns migration guidance even when invoked without historical arguments.

Stage 5 retires the public selected-DNN initial-model route. Historical readers and internal centralized/federated executors retain their established contracts. The standalone model bundle needs an explicit future federation adapter. Use `pipelines` for the available IDS stages and their `requires` dependencies. Historical centralized training appears as `retired_public`.

## Current checked artifacts

| Artifact | Path |
| --- | --- |
| Source manifest | data/ids/recovery/mitm-v1/manifest.json |
| Dataset profile | data/ids/recovery/mitm-v1/profile.json |
| Recovery evidence and receipt | data/ids/recovery/mitm-v1/recovery.json |
| Manual preparation handoff | data/ids/manual-mitm-repaired-v2/preparation.json |
| Grouped split | data/ids/split-mitm-repaired-v2/split.json |
| Frozen preprocessing | data/ids/split-mitm-repaired-v2/preprocessing/preprocessing.json |
| Completed model bundle | runs/ids/stage4-mitm-v2-attempt-06/model/bundle.json |
| Selected weights | runs/ids/stage4-mitm-v2-attempt-06/model/weights.pt |
| Verified held-out report | runs/ids/stage4-mitm-v2-attempt-06/evaluation-streamed/test-report.json |

A final artifact is required before consuming its output. Check progress.json for operation status. Each new operation uses a fresh directory.

MITM is recovered from its readable PCAP, retaining all 1,229 frames and inherited published capture labels. Scalar columns select the first emitted occurrence. Packet evidence preserves every occurrence and distinguishes observed measurements from zero-filled non-emitted fields. Unsupported fields fail preflight. The corrected CSV has the original ordered 63-column layout. Its predictor selection remains the existing 37 fields.

The new manual handoff reuses 22 unchanged shards after full source-to-shard comparison of values, identities, labels and counts. It regenerates MITM. Manifest version 1.1 binds the recovery receipt. Preparation version ids.preparation.v1.1 binds reuse verification. Historical v1 artifacts remain usable through explicit paths.

## Training and comparison

The completed Stage 4 run is `runs/ids/stage4-mitm-v2-attempt-06`. All 100 epochs finished, selecting epoch 83. Reload verification and independent held-out report checks passed. Test accuracy is 98.450162 percent, macro-F1 is 0.62969407 and benign FPR is 0.206781 percent. See the [full results and class-support limitations](../reports/IDS_STAGE_4_REAL_CHECKPOINT_AND_HELDOUT_REPORT_2026-12-12.md). Earlier attempts remain preserved. The direct commands below describe separate experiments and require unused output directories.

The baseline configuration explicitly selects CUDA fused Adam through `adam_backend: fused_cuda`. For CPU experiments, use `device: cpu` and `adam_backend: standard` in a separate configuration. Pin the same optimizer backend across paired comparison runs. Fused and standard implementations can differ by Float32 rounding.

Normal traffic already participates in training, selection validation and reserved testing under the same split policy as attack traffic. All ten recordings keep the label Normal. The rows below come from the accepted MITM-v2 split, not the historical selected DNN file.

| Normal recording | Training rows | Selection-validation rows | Reserved-test rows |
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

Another 1,569,388 Normal rows remain reserved for local validation and 840,744 for trusted data. These reservations follow the established policy for attack classes too. Initial checkpoint selection uses selection validation; it does not use either reservation or the test data. Whole cleaned predictor groups stay together across all roles. This construction provides a training/validation/test evaluation while keeping identical cleaned patterns together.

On the reserved test set, any Normal observation predicted as an attack is a false alarm. The existing evaluate-ids command writes test-report.json with overall benign_fpr and a normal_sources map containing rows, false_positives and benign_fpr for each recording. Per-recording false-positive rate is false_positives divided by rows. Overall false-positive rate uses the total false positives divided by all Normal test rows, rather than the unweighted average of recording rates.

A complete-recording holdout is an optional future experiment for new-recording generalization. It is not a missing Normal train/validation/test split or a requirement for completing this baseline.

The earlier runs/ids/initial-mitm-v2 attempt was incomplete at the December 12 implementation check and is retained as historical evidence. The completed attempt-06 bundle and held-out report above provide the current baseline results. See [Normal split verification](../reports/IDS_NORMAL_SPLIT_IMPLEMENTATION_2026-12-12.md) for the frozen per-recording support.

Once preprocessing has completed, use the active split for both experiments. These commands start substantial production training. Select new output names if these directories already exist.

```powershell
.venv/Scripts/python.exe scripts/edgefl.py train-ids --split data/ids/split-mitm-repaired-v2/split.json --config configs/ids_training.json --output runs/ids/reference-next
.venv/Scripts/python.exe scripts/edgefl.py train-ids --split data/ids/split-mitm-repaired-v2/split.json --config configs/ids_training_weighted.json --output runs/ids/weighted-next
.venv/Scripts/python.exe scripts/edgefl.py compare-ids-runs --reference runs/ids/reference-next/bundle.json --weighted runs/ids/weighted-next/bundle.json --output runs/ids/paired-next.json
```

The weighted configuration assigns Fingerprinting and MITM weight 2, with all other classes at 1. The reference and weighted runs share preprocessing, split, seed, training budget, and model architecture. Every completed epoch publishes history.json atomically. Named class metrics include precision, recall, rows, distinct cleaned groups, and distinct model inputs after Float32 preprocessing. Absent support has an explicit reason and null recall. Comparison reports metric levels, signed differences and percentage-point differences, including Normal false alarms.

Select checkpoints using selection-validation macro-F1, then lower Normal false alarm rate, then earlier epoch. Reserve locked test evaluation for frozen research decisions.

```powershell
.venv/Scripts/python.exe scripts/edgefl.py evaluate-ids --checkpoint runs/ids/reference-next/bundle.json --split data/ids/split-mitm-repaired-v2/split.json --output runs/ids/test-next
```

Use `--streaming` with evaluate-ids to score every test observation without creating dense test arrays. This mode produced the accepted attempt-06 report after array-based evaluation exhausted disk space. It uses the frozen membership and transformer, preserves observation order, and records distinct cleaned and encoded input support. Per-recording false positives and the confusion matrix use the same prediction pass.

The bundle references the profile, split, weights, transformer, training history and preprocessing lineage. Old transformers and membership cannot be substituted into the corrected experiment. Future federation consumes a separate integration of this bundle contract.

## Fresh reproduction under researcher control

Recovery and CSV preparation are explicitly invoked. They are never triggered by training. The following example deliberately uses fresh reproduction directories.

```powershell
.venv/Scripts/python.exe scripts/edgefl.py repair-ids-csv --pcap "archive/Edge-IIoTset dataset/Attack traffic/MITM (ARP spoofing + DNS) Attack.pcap" --output data/ids/recovery/mitm-next
.venv/Scripts/python.exe scripts/prepare_ids_csv.py --manifest data/ids/recovery/mitm-next/manifest.json --profile data/ids/recovery/mitm-next/profile.json --reuse-preparation data/ids/manual/preparation.scope-v1.json --output data/ids/manual-mitm-next --workers 4
.venv/Scripts/python.exe scripts/edgefl.py split-ids-data --prepared data/ids/manual-mitm-next/preparation.json --output data/ids/split-mitm-next --seed 11
.venv/Scripts/python.exe scripts/edgefl.py fit-ids-preprocessing --split data/ids/split-mitm-next/split.json --output data/ids/split-mitm-next/preprocessing
```

The splitter performs the same indexing and preparation checks used by validate-ids-preparation. A separately invoked validate-ids-preparation --report check builds and removes its own temporary audit index. Budget disk space for it and run it sequentially with split creation.

## Allocation and research limits

Shared allocation comes from configs/ids_split.json. Targets are 56 percent training, 14 percent local validation, 7.5 percent trusted, 7.5 percent selection validation, and 15 percent test. Whole cleaned predictor groups are assigned globally across sources. Ratios can deviate when large groups are indivisible.

The configured ICMP exception requires train, selection validation and test coverage. Other labels require all five roles. Coverage conflicts invoke bounded deterministic repair, whose limits are recorded. Failed bounded search does not prove global infeasibility.

Interpret rare-class recall with row and post-transform group counts. Corrected CSV structure does not establish accuracy, independent attack incidents, or generalization to new recordings. Additional uniform packet features and within-recording temporal experiments remain separate research work.
