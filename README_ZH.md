# 巧家县草地退化早期预警

本仓库提供论文配套的选取数据、代码、参数和图件。

## 查看顺序

1. [论文与材料对应索引](docs/MANUSCRIPT_INDEX.md)：按章节、图号和表号定位文件。
2. [数据字典](research_data/metadata/data_dictionary.md)：核对字段、单位和栅格编码。
3. `analysis/`、`parameters/`：查看方法代码、分区参数和分位数设置。
4. `research_data/`、`figures/`：查看结果数据、图件及源表。

2019—2021年为初始参考期，2022—2024年用于规则开发，2025年4—7月用于预警，8—9月用于遥感回溯评价。固定2021年分区用于参数分配和结果汇总，历年历史分区用于定义参照像元组。

在仓库根目录运行 `python research_data/code/verify_results.py` 可核对结果表。收录范围见[材料范围](docs/MATERIAL_SCOPE.md)，原始数据来源见[数据来源](research_data/metadata/source_access.md)，文件校验值见[清单](docs/FILE_INVENTORY.csv)。
