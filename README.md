# Qiaojia grassland degradation early warning

Selected research materials accompanying **A Remote Sensing Method for Early Warning of Grassland Degradation Before Peak Growth in Mountainous Southern China**.

Start with the [manuscript-to-material index](docs/MANUSCRIPT_INDEX.md) or its [CSV version](docs/manuscript_index.csv). [中文说明](README_ZH.md).

## Repository map

| Folder | Contents |
|---|---|
| [analysis/](analysis/) | Selected feature, clustering, reference-rule, threshold-selection and fixed historical-threshold comparison routines |
| [parameters/](parameters/) | Fixed partition settings and selected zone-specific percentile rules |
| [research_data/spatial/](research_data/spatial/) | Final 2021 zones and 2025 warning, urgency, fixed-threshold comparison and analysis-domain rasters |
| [research_data/tables/](research_data/tables/) | Development/evaluation counts, zone areas and patch inventory |
| [research_data/figure_data/](research_data/figure_data/) | Growth-curve, elevation-band and zone summaries |
| [research_data/metadata/](research_data/metadata/) | Grid, data dictionary, source access and file provenance |
| [figures/](figures/) | Main figures and supplementary Figures S1–S2 |
| [docs/](docs/) | Article correspondence and package inventory |

## Study periods

2019–2021 supplies the initial reference; 2022–2024 is the rule-development period. Target-year April–July data produces the 2025 warnings. August–September FVC supplies the retrospective evaluation using satellite-derived degradation reference data. Fixed 2021 zones assign percentile levels and support reporting; annual historical zonings define the reference peer groups.

The included comparison counts yield 90.41% precision and 12.55% recall over the valid 2025 evaluation domain. Full warning area is 13.3910 km². See [Table 5 source](research_data/tables/method_comparison_2025.csv) and the [data dictionary](research_data/metadata/data_dictionary.md) for fields, units and raster codes.

## Check the included aggregates

```bash
python research_data/code/verify_results.py
```

This check uses the included CSV files. Analysis routines requiring monthly inputs or candidate caches use the documented `inputs/` directories; those large inputs are not included in this selected package. Input access is described in [source_access.md](research_data/metadata/source_access.md).

See [FILE_INVENTORY.csv](docs/FILE_INVENTORY.csv) for file sizes and SHA-256 checksums. Numerical values are retained from the prepared supplementary package. Internal identifiers have been normalized to manuscript terminology; source identifiers and checksums are recorded in the provenance tables. This repository is being assembled privately; public access and reuse terms will be set by the authors.

## Manuscript version and terminology

This material index corresponds to the English manuscript identified in [manuscript_version.json](docs/manuscript_version.json). Captions are in [FIGURE_CAPTIONS.md](docs/FIGURE_CAPTIONS.md). See [TERMINOLOGY.md](docs/TERMINOLOGY.md) for the correspondence between manuscript terms and retained filenames, and [MATERIAL_SCOPE.md](docs/MATERIAL_SCOPE.md) for included and omitted material.
