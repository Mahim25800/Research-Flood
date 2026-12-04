# H4 numerical verification closeout

Completed 3 December 2026, 02:24 BDT, in the original research environment.

| Campaign | Verified evaluations | Failures |
|---|---:|---:|
| H1 | 396 | 0 |
| H2 | 330 | 0 |
| H3 | 216 | 0 |
| Total | 942 | 0 |

All saved score hashes and metrics were checked against the frozen results. Maximum absolute metric difference: 7.771561172376096e-16. See H4_CLOSEOUT.json, the three completed full ledgers, LEDGER_EXPORT_PROVENANCE.json and raw_score_manifest_942.csv. These are records of completed verification, not new independent end-to-end replication.

The consolidated analysis preserves the historical archived joint arm separately from the schedule-matched joint arm. H3 selected Tent learning rate 0.0001, EATA diversity 0.50 and SAR recovery threshold 0.02 on previously studied Kuro Siwo development events. H2 joint AP is 60.27% on ImpactMesh and 66.67% on GEOID-Flood. Mean AP differences versus ordinary self-training are +14.45 and +1.16 percentage points. The H2 joint arm leads the development-selected baselines in mean AP on ImpactMesh but not on GEOID-Flood, where intervals span zero. Terrain reduces false alarms versus darkness alone on all 22 events while increasing mean misses. The post-hoc contrasts and uncertainty are reported in paired_contrasts_pp.csv; negative and inconclusive results are retained. The included offline verifier recalculates event/cohort aggregation, exact sign tests, Holm adjustments and (with NumPy) bootstrap intervals from structured records.

Raw score arrays, labels, prepared raster datasets and checkpoint binaries are omitted from this release pending redistribution review. The manifest identifies required files by expected SHA-256. For authorized access, contact the corresponding author. No independent pixel-level re-verification is claimed for a reader of this metadata-only archive.
