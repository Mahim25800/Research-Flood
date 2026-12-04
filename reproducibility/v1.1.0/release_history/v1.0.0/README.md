# PX1 reproducibility package v1.0.0

Research: When do dark-water pseudo-labels help test-time adaptation in SAR flood mapping?

This local Zenodo deposit candidate includes an exact-content, checkpoint-excluded copy of the frozen public reproduction release at commit e233cddf7ba7a9518bf1d5ecc7d410124f93f311, the latest three-seed event-statistics comparator runs, original verification reports, summary CSVs, and supporting readiness CPU analysis.

## Contents
- pinned_public_release/: 144 tracked files, including earlier frozen metadata, code and summaries. Its original SHA256SUMS is preserved; nine weight files named in it are intentionally absent. CHECKPOINT_MANIFEST.json lists the excluded paths, hashes and public URLs. Do not interpret the original missing weight checks as package corruption.
- event_statistics/: original runner files, frozen protocols and hashes, completion/result manifests, verified reports, baseline adapter and audit scripts, archived physics result metadata at the verifier's expected paths, and 330 method-event-seed rows, 110 event-method rows and 10 cohort-method rows. Both run.py filenames are preserved under their respective cohort directories.
- readiness_cpu/: fixed CPU analysis plan and report.
- project_metadata/: existing software licence, citation and dependency files.
- LICENSE_AND_ATTRIBUTION.md: attribution, licensing and unresolved rights.
- SHA256SUMS.txt: checksums for every packaged file except itself.

## Verify
1. Extract the ZIP. Run python verify_package.py at its root for SHA-256 verification and summary readback. Python standard library only.
2. Run python pinned_public_release/verify_headlines.py from the pinned_public_release directory (change into that directory first).
3. The original event_statistics/revision/analysis/verify_external_event_baselines.py supports metadata-only audit and raw-score readback with the documented inputs. The metadata-only mode requires numpy and scikit-learn. The frozen runner scripts require the original Kaggle input layout and GPU dependencies; they are archived for inspection, not claimed to run with this ZIP alone.
4. Full pixel-level AP verification or GPU reruns require the original archived score arrays, selected radar and label inputs, and checkpoint binaries. Arrange access through the corresponding author; verify all recovered files against the frozen hashes. No raw inputs, weights or pixel arrays are included. The original verification reports record the prior score-level checks; this package verifies metadata and aggregation, not a new pixel-level experiment.

The event-stat comparison is post hoc: 13 ImpactMesh and nine GEOID-Flood activations; seeds 0,1,2; Tent, EATA, SAR, CoTTA and archived physics; common threshold 0.430. AP is floodwater only. Miss and FPR are proportions. Seeds averaged within events, events equally weighted. EATA admitted only 1-2 updates; SAR reset after every update; results are configuration-specific.

Public commit: https://github.com/Mahim25800/Research-Flood/tree/e233cddf7ba7a9518bf1d5ecc7d410124f93f311
Preregistration: https://osf.io/wv4se/

This is a local candidate, not an already published release. Review rights, author approval, and metadata before depositing. Do not publish the unpublished paper or private data.
