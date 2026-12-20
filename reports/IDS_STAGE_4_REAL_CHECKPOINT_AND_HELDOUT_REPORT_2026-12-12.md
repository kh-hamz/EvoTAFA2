# Hamza, completed real checkpoint and held-out evaluation

Stage 4 completed on December 12, 2026. All 100 configured epochs finished. The selected checkpoint is from epoch 83. Fresh-process reload and validation reproduction passed. All 2,682,022 reserved-test rows were evaluated, and independent report reconciliation passed.

## Deliverables

| Artifact | Location |
| --- | --- |
| Selected checkpoint weights | [weights.pt](../runs/ids/stage4-mitm-v2-attempt-06/model/weights.pt) |
| Model bundle and checked references | [bundle.json](../runs/ids/stage4-mitm-v2-attempt-06/model/bundle.json) |
| Full epoch history | [history.json](../runs/ids/stage4-mitm-v2-attempt-06/model/history.json) |
| Fresh-process checkpoint verification | [bundle-verification.json](../runs/ids/stage4-mitm-v2-attempt-06/model/bundle-verification.json) |
| Held-out report and confusion matrix | [test-report.json](../runs/ids/stage4-mitm-v2-attempt-06/evaluation-streamed/test-report.json) |
| Independent held-out report verification | [test-report-verification.json](../runs/ids/stage4-mitm-v2-attempt-06/evaluation-streamed/test-report-verification.json) |
| Completed execution and child exit codes | [execution.json](../runs/ids/stage4-mitm-v2-attempt-06/execution.json) |

The bundle accompanies the weights with their feature interpretation, transformer, labels and lineage. Preserve its checked references for reproducibility.

## Aggregate results

| Measure | Selected validation checkpoint | Held-out test |
| --- | ---: | ---: |
| Observations | 1,341,118 | 2,682,022 |
| Macro-F1 | 0.57995957 | 0.62969407 |
| Benign false-positive rate | 0.131907% | 0.206781% |
| Accuracy | Recorded in epoch history | 98.450162% |

The test confusion matrix contains 2,640,455 correct classifications and 41,567 errors. There are 3,477 false positives among 1,681,487 Normal observations. All ten included Normal recordings contribute test observations.

## Per-class held-out results

Precision, recall and F1 are rounded to four decimals. Group columns count distinct cleaned predictors and distinct encoded Float32 model inputs.

| Class | Rows | Cleaned groups | Model inputs | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 1,681,487 | 77,280 | 76,366 | 1.0000 | 0.9979 | 0.9990 |
| Backdoor | 3,729 | 3,568 | 397 | 0.9906 | 0.9563 | 0.9731 |
| DDoS_HTTP | 34,353 | 34,169 | 23,923 | 0.8215 | 0.4782 | 0.6045 |
| DDoS_ICMP | 167 | 1 | 1 | 0.0196 | 1.0000 | 0.0384 |
| DDoS_TCP | 303,018 | 19,611 | 19,611 | 0.9974 | 0.9998 | 0.9986 |
| DDoS_UDP | 480,243 | 10,644 | 10,644 | 1.0000 | 0.9938 | 0.9969 |
| Fingerprinting | 120 | 79 | 79 | 0.0000 | 0.0000 | 0.0000 |
| MITM | 160 | 64 | 64 | 1.0000 | 0.3500 | 0.5185 |
| Password | 158,008 | 156,225 | 88,856 | 0.8443 | 0.9788 | 0.9066 |
| Port_Scanning | 3,385 | 2,295 | 2,295 | 1.0000 | 0.4425 | 0.6136 |
| Ransomware | 1,639 | 1,387 | 198 | 0.9907 | 0.8438 | 0.9114 |
| SQL_injection | 7,681 | 7,634 | 7,163 | 1.0000 | 0.1712 | 0.2924 |
| Uploading | 5,645 | 5,375 | 5,014 | 0.9689 | 0.4694 | 0.6325 |
| XSS | 2,387 | 2,320 | 2,142 | 0.7943 | 0.2086 | 0.3305 |

## False alarms by Normal recording

| Recording | Test rows | False positives | False-positive rate |
| --- | ---: | ---: | ---: |
| Distance | 169,731 | 55 | 0.0324% |
| Flame_Sensor | 159,053 | 0 | 0.0000% |
| Heart_Rate | 24,475 | 86 | 0.3514% |
| IR_Receiver | 194,784 | 22 | 0.0113% |
| Modbus | 23,691 | 0 | 0.0000% |
| Soil_Moisture | 177,131 | 219 | 0.1236% |
| Sound_Sensor | 224,984 | 4 | 0.0018% |
| Temperature_and_Humidity | 255,230 | 2,780 | 1.0892% |
| Water_Level | 341,066 | 133 | 0.0390% |
| phValue | 111,342 | 178 | 0.1599% |
| Total | 1,681,487 | 3,477 | 0.2068% |

Per-recording counts use the same predictions as the overall confusion matrix. Overall FPR uses the summed counts. Temperature and Humidity accounts for 2,780 of the 3,477 false alarms.

## Training configuration and execution decisions

The model is a 168 to 128 to 64 to 14 MLP, trained on 12,926,618 observations per epoch using seed 11, learning rate 0.001, batches of 256 and unit class loss weights. The run completed 100 epochs. Selection maximizes validation macro-F1, then minimizes benign FPR, then favors the earlier epoch.

CUDA fused Adam was selected to reduce execution overhead. This backend is explicitly stored as adam_backend=fused_cuda in the configuration and bundle. A probe observed a maximum parameter difference of approximately 7.45e-9 from standard Adam after one update. The fused-update regression passed with Float32 tolerance. CPU and CUDA regression checks also confirmed identical standard-Adam parameter trajectories after combining diagnostic transfers.

Completed arrays were reused through a hash-checked cache. Shapes, types, finite values, class counts, split identity and preprocessing identity were verified. Failed attempts and their logs were preserved. Windows progress-file sharing failures were addressed through bounded atomic-write retries and telemetry handling.

Array-based test evaluation exhausted disk space. The successful evaluation streamed every test observation from the frozen database using its identity index. It preserved row order and used the frozen transformer. This avoided large temporary sorts and additional dense array allocation. Streaming and materialized reports matched in regression testing.

## Acceptance and evidence

Independent verification confirmed the selected model reloads, its prediction fixture matches, and its validation metrics reproduce. Report verification recomputed accuracy, class F1, macro-F1, precision, recall, class counts and Normal FPR from the confusion matrix and recording counts. It checked all 14 classes, all ten Normal recordings, and the model/split/report identities.

All 51 focused IDS and shared Phase D unit tests passed. Additional streaming and reconciliation checks passed, and Ruff lint passed.

| Artifact | SHA-256 |
| --- | --- |
| Weights | 6267ff1d074493f3f68d9a68d0c8d2dc02f1e8a3445d18756129bf7e0cf52961 |
| Bundle | 6013b2d368b6d23d15dd0297b57c5efe0227cefdae724407a7841da137b22309 |
| Split | 628181ff6ce8895af8509af56629c42495b3be494713400773220753c82fcf99 |
| Test report | f347923abc53f015c2973f41d639a12d7ed34af14893c8a767872223df8a6f9c |

## Research interpretation

These results describe a single-seed unweighted centralized baseline on the accepted grouped CSV split. The accuracy and macro-F1 reflect different aspects of its unequal class performance.

Fingerprinting recall is zero. MITM recall is 35 percent. SQL injection and XSS recall are about 17.12 and 20.86 percent. ICMP recall is 100 percent on one repeated held-out input, while its precision is only about 1.96 percent. Encoded-input collisions, sparse rare-class training diversity and the ICMP coverage exception remain part of the interpretation.

The results cover the frozen within-archive split. Whole-recording generalization, federated integration and the broader Phase H research evaluation remain separate work.
