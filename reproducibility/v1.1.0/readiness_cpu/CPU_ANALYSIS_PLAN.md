# Fixed post-hoc CPU analysis plan

Written before computing the new statistics on 25 November 2026. The 22 activations and earlier aggregate outcomes were already known, so this is an exploratory post-hoc plan.

Use all 13 frozen ImpactMesh ResNet-50 activations and all nine GEOID-Flood ResNet-50 activations. Preserve their archived floodwater-only labels, scored support and equal activation weighting. Use the original frozen ImpactMesh comparison and its archived source-only control. Use the verified ResNet-50 six-arm comparison for GEOID-Flood. 

For the continuous model-free control, score each pixel by negative post-event VV backscatter in dB without fitting a threshold or calibrating it against labels. If the frozen scored support contains radar-invalid pixels, tie them below all valid scores. Compare unrounded floodwater AP with the archived network arms. Summarize joint-minus-radar AP by activation, with paired bootstrap intervals.

For headroom, use one minus the **source-only AP** as the predictor and joint-minus-ordinary AP as the response. Using the source score keeps the subtracted ordinary AP out of the predictor. Report within-cohort Spearman correlations and their activation-count-weighted mean. Assess the directional positive association with 10,000 permutations of response ranks within cohorts, seed 20261125. The predictor uses evaluation labels, so the test cannot validate a deployment rule. A consistent direction would support a descriptive association, with causal interpretation still limited by the observational design.
