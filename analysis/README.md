# Analysis code

| File | Function |
|---|---|
| partition_features.py | Monthly NDVI and environmental features, weights and isolated-pixel handling |
| streaming_xmeans.py | Streaming X-means clustering |
| reference_rules.py | Monthly thresholds, persistence and peak-season degradation references |
| spatiotemporal_warning.py | Zone-specific percentile selection and target-year warning evaluation |
| fixed_threshold_comparison.py | Fixed historical-threshold method comparison |
| fixed_threshold_rules.py | Historical thresholds and comparison predictions |
| terrain_validation.py | Elevation- and slope-stratified evaluation |

Settings are in `../parameters/`. Full analysis routines expect monthly arrays in `inputs/cache/` and candidate arrays in `inputs/candidates/`. The grid template is `inputs/candidates/grid_template_2025_10m.tif`. Existing `proxy_YEAR.npy` cache names refer to the satellite-derived degradation reference arrays. Input availability is described in [material scope](../docs/MATERIAL_SCOPE.md).

Run `python research_data/code/verify_results.py` from the repository root to check the included tables without external inputs.
