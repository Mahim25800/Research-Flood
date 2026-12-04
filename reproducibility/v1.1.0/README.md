# PX1 reproducibility package v1.1.0

Research: Dark-water pseudo-labels for test-time adaptation in SAR flood mapping: event-level gains and operating-point trade-offs.

This deposit candidate extends v1.0.0 (https://doi.org/10.5281/zenodo.24630096). It preserves the earlier frozen public release and original comparator records, and adds the completed post-hoc November 30 H1-H4 campaign. The earlier title and historical notes in unchanged original files refer to v1.0.0.

## Contents
- pinned_public_release/, event_statistics/, readiness_cpu/, project_metadata/: retained original materials.
- release_history/v1.0.0/: previous README, audit and checksum list (historical checksums apply to the previous version).
- h1_h4/revision/generated/: five frozen GPU runners, protocols, manifests and complete structured results. H1: 396 sensitivity evaluations, H2: 330 schedule-matched controls, H3: 216 development evaluations.
- h1_h4/revision/generated/h4_final_verification_20261203/: 942 seed-level evaluation records, 942 raw-score hash references, full numerical audit ledgers, H4 closeout, consolidated statistics, event/cohort CSVs, paired contrasts and original verifier.
- SHA256SUMS.txt: every included file except itself. CHECKPOINT_MANIFEST.json retains original checkpoint hashes and references.
- LICENSE_AND_ATTRIBUTION.md: original rights/attribution notes and v1.1.0 addition.

## Verification
Extract the ZIP and run python verify_package.py (historical summaries and all package checksums), then python verify_h1_h4.py (new result and protocol hashes, row identities, confusion metrics, selected configurations, aggregation and ledger agreement). Both scripts support standard-library checks; install NumPy to additionally reproduce all 104 original bootstrap confidence intervals. The original pinned_public_release/verify_headlines.py can be run from its own directory. No GPU is necessary for these metadata/summary checks.

H4 independently recomputed AP, IoU, miss, FPR, FDP, confusion counts and matched-FPR recall from every saved prediction array in the original research environment: 942/942 passed, zero failures, maximum floating-point difference 7.77e-16. The present package documents that completed audit; without raw scores it cannot independently repeat pixel-level AP or model training. The included original verify_raw_scores.py is archived for use with authorized inputs and the original directory layout; it requires numpy, scikit-learn, requests and Kaggle SDK plus authenticated access when fetching missing data. The manifest provides expected score/label hashes and portable locators. The exported full audit ledgers replace local machine paths only; LEDGER_EXPORT_PROVENANCE.json records original and exported hashes.

## Access and interpretation
Raw radar inputs, target label arrays, source checkpoint binaries, the prepared Kuro Siwo development archive and approximately 11 GB of private score arrays are excluded pending redistribution review. Request authorized access to archived arrays and required inputs through corresponding author Tanvir Ahmed (tanvir.ahmed@aiub.edu); access is subject to applicable permissions, not guaranteed public download. Public data and checkpoint references are documented in the frozen protocols, prior release and CHECKPOINT_MANIFEST.json. The frozen GPU runners are archived as executed; they require original inputs and environment. The H2 runner embeds its physical-rule implementation; the separate current working-tree tta_px1.py is not the frozen source version and is deliberately not substituted. Do not equate saved-score verification with independent end-to-end replication.

H1 and H2 are post-hoc on 13 ImpactMesh and nine GEOID-Flood activations, three checkpoints. H3 uses eight previously studied Kuro Siwo activations and nine configurations; this is development selection, not a blind test. H3 selects Tent LR 0.0001, EATA diversity 0.50 and SAR recovery 0.02. Original physics and schedule-matched joint results are distinct. Seeds averaged within events, then events weighted equally. CSV evaluation_records_942.csv uses metric proportions; cohort_metrics_percent.csv and event_metrics_percent.csv use percentages; paired_contrasts_pp.csv reports percentage-point effects, unadjusted intervals and group-specific Holm-adjusted sign tests. Negative and inconclusive results are retained. The campaign is exploratory; it does not replace the publicly preregistered GEOID primary comparison.

Public code provenance: https://github.com/Mahim25800/Research-Flood/tree/e233cddf7ba7a9518bf1d5ecc7d410124f93f311
GEOID preregistration: https://osf.io/wv4se/
Prior deposit: https://doi.org/10.5281/zenodo.24630096

This is a local release candidate. Confirm author approvals, rights and metadata before publishing. No unpublished manuscript, journal submission documents or credentials are included.
