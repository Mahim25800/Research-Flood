# Licence and attribution

The existing project repository includes an MIT licence for the project software; its original text is preserved in project_metadata/LICENSE. The code licence does not automatically relicense third-party material or experimental data. The pinned reproduction release itself does not contain a standalone licence file. Confirm author consent and the scope of the MIT licence for the included original code before deposit. CC BY 4.0 is appropriate for original result summaries/documentation only after the rights holders approve it; this archive does not grant a new licence on their behalf.

Upstream sources and attribution:
- SSL4EO-S12, Wang et al., arXiv:2211.07044: https://github.com/zhu-xlab/SSL4EO-S12 . The pinned README identifies the Sentinel-1 source encoder weights as CC BY 4.0. Fine-tuned checkpoint redistribution still needs a documented rights review.
- Sen1Floods11: https://github.com/cloudtostreet/Sen1Floods11 . Refer to upstream data licence; raster files are excluded.
- GEOID-Flood and ImpactMesh-Flood: frozen protocols and public/preregistration references in the original pinned README and protocol files. Do not treat metadata publication as permission to redistribute third-party rasters or labels.
- Original methods: Tent (Wang et al.), EATA (Niu et al.), SAR (Niu et al.), CoTTA (Wang et al.). The included PX1 code is a binary-segmentation port, not a claim to redistribute those projects' original software. Retain attribution and check any borrowed code licence before depositing.
- Preregistration: https://osf.io/wv4se/

Nine checkpoint binaries are withheld pending redistribution clearance; CHECKPOINT_MANIFEST.json preserves their exact SHA-256 hashes and pinned public references. No raw rasters, labels, private score arrays, unpublished manuscript, LaTeX, journal files or Kaggle credentials are intentionally included. Verify metadata/summary redistribution permissions and any third-party obligations with the authors. No licence permission or author approval is fabricated.


## v1.1.0 additions
Kuro Siwo: Bountos et al., NeurIPS 2024, Kuro Siwo: 33 billion m^2 under the water. https://github.com/Orion-AI-Lab/KuroSiwo ; https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-GeoTIFFs . The archived development dataset README identifies CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The converted private development raster/label archive is not included; only its roster, attribution, expected hashes and experimental metadata are provided. Retain all original upstream notices. No new licence is granted on behalf of third-party rights holders. Confirm licence scope for new original code and summaries before public deposit.
