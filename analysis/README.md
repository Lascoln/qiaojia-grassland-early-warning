# Analysis routines

| File | Role |
|---|---|
| partition_features.py | Monthly curve and ecological features, weighting and singleton cleanup |
| streaming_xmeans.py | X-means fitting routines |
| reference_rules.py | Conditions for valid historical references and persistent low-NDVI rules |
| zone_adaptive.py | Development-period zone-specific percentile selection and evaluation |
| fixed_baseline.py; fixed_baseline_helpers.py | Fixed historical-threshold comparator |
| terrain_validation.py | Elevation/slope stratified evaluation |

Settings are in `../parameters/`. Routines are retained from the prepared selected-code package. The large monthly inputs and candidate/cache arrays are supplied separately through the paths used by each routine. For the included aggregate tables alone, run `python research_data/code/verify_results.py` from the repository root.

## Input naming

The georeferencing template is named `inputs/candidates/grid_template_2025_10m.tif`. It provides the analysis grid. Monthly arrays, candidate bit fields and eligibility arrays retain their documented input structure. The comparison methods are identified as `spatiotemporal_comparison` and `fixed_historical_baseline`.
