# Qiaojia grassland degradation early warning

Supporting data and code for **A Remote Sensing Method for Early Warning of Grassland Degradation Before Peak Growth in Mountainous Southern China**.

[Article index](docs/MANUSCRIPT_INDEX.md) · [Data dictionary](research_data/metadata/data_dictionary.md) · [中文说明](README_ZH.md)

## Contents

| Directory | Contents |
|---|---|
| [analysis/](analysis/) | Growth-zone features, clustering, warning rules and method comparison |
| [parameters/](parameters/) | Partition settings and selected percentile levels |
| [research_data/](research_data/) | Six spatial products, result tables, figure source tables and metadata |
| [figures/](figures/) | Figures 1–6 and supplementary Figures S1–S2 |
| [docs/](docs/) | Manuscript index, figure captions, article identification and file checksums |

## Method and results

The initial reference period is 2019–2021, rule development uses 2022–2024, and the target year is 2025. April–July NDVI produces the warnings; August–September FVC provides the satellite-derived degradation reference for retrospective evaluation. Annual historical zones define reference peer groups. Fixed 2021 zones assign percentile levels and summarize results.

The 2025 results give **90.41% precision**, **12.55% recall**, and **13.3910 km²** of warning area. See [method_comparison_2025.csv](research_data/tables/method_comparison_2025.csv) for the evaluation counts.

## Verify the result tables

```bash
python research_data/code/verify_results.py
```

The check requires Python 3 and the standard library. Dependencies for the analysis routines are listed in `requirements.txt`. See [material scope](docs/MATERIAL_SCOPE.md) for available inputs and remaining omissions, [input sources](research_data/metadata/source_access.md) for data access, and [file inventory](docs/FILE_INVENTORY.csv) for SHA-256 checksums.
