# Analysis routines

| File | Role |
|---|---|
| partition_features.py | Monthly curve and ecological features, weighting and singleton cleanup |
| streaming_xmeans.py | X-means fitting routines |
| reference_rules.py | Reference eligibility and persistent low-NDVI rules |
| zone_adaptive.py | Development-period zone-specific percentile selection and evaluation |
| fixed_baseline.py; fixed_baseline_helpers.py | Fixed historical-threshold comparator |
| terrain_validation.py | Elevation/slope stratified evaluation |

Settings are in `../parameters/`. Routines are retained from the prepared selected-code package. The large monthly inputs and candidate/cache arrays are supplied separately through the paths used by each routine. For the included aggregate tables alone, run `python research_data/code/verify_results.py` from the repository root.
