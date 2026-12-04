# External event-stat TTA baselines

Kaggle accepted version 1 of both private GPU scripts on 25 November 2026.
Both returned `RUNNING` on the first status check.

| Cohort | Archived selection | Checkpoint seeds | Expected method rows | Private Kaggle job |
| --- | ---: | --- | ---: | --- |
| ImpactMesh | 13 events, 516 chips | 0, 1, 2 | 156 | [ImpactMesh](https://www.kaggle.com/code/mostofaseum/px1-impactmesh-event-stat-tta-baselines) |
| GEOID-Flood | 9 events, 424 windows | 0, 1, 2 | 108 | [GEOID-Flood](https://www.kaggle.com/code/mostofaseum/px1-geoid-event-stat-tta-baselines) |

Both cohorts reuse the same three SSL4EO ResNet-50 source checkpoints and the
0.430 source threshold. The ImpactMesh and GEOID-Flood specs pin the archived
chip order and scored floodwater and dry-pixel support for every event.
Permanent water and nodata are excluded from scoring. GEOID-Flood uses only
the pinned radar and label shards because the adapters take VV and VH.

The four PX1 v2 segmentation ports retain their original gradient updates on
minibatches of eight event crops for 200 steps, with source-mean imputation
at radar-invalid locations. Inference fixes BatchNorm buffers using 50 new
forwards over the event crop stream. For CoTTA this is done for both the EMA
teacher and source anchor, and its confidence-triggered 32-view prediction
remains enabled. ImpactMesh uses the checkpoint seed for adaptation. GEOID-Flood
uses adaptation seed 0 for each checkpoint, as in the archived crossover.

EATA Fisher uses 20 source-only batches with seed 1729, with the byte hashes
and order of all 252 Sen1Floods11 training radar inputs pinned in each protocol.
Per-arm logs track reliable pixels, skipped updates, and recoveries so that
ranking comparisons can be interpreted alongside the adaptation behavior.

Before submission, both scripts compiled and passed a synthetic forward/update
check for all four adapters. Fixed-stat inference gave the same chip logits
when evaluated alone and alongside a chip with a different distribution.
Only the runner and kernel metadata were uploaded to Kaggle.

Each job saves float32 score arrays, scoring truth hashes, AP, IoU, miss rate,
dry-pixel FPR, FDP and recall at 2% and 5% FPR. For verification, confirm the
completed run manifest and its result checksum, check the complete row roster
against the freeze, verify each truth and score checksum, and recompute the
metrics before averaging the three seeds within activation. This is a post hoc
comparison on two previously evaluated external cohorts.
