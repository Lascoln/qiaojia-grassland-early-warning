"""Evaluate the fixed 2019–2021 baseline with the selected zone percentiles."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


import fixed_baseline_helpers as common

PACKAGE = Path(__file__).resolve().parents[1]
OUT = PACKAGE / "run_output" / "fixed_baseline"
FINAL = PACKAGE / "run_output" / "zone_adaptive"
SIU_SUPPORT = PACKAGE / "inputs" / "candidates"


def read_final_rules() -> dict[int, dict]:
    rows = list(csv.DictReader((FINAL / "selected_zone_thresholds.csv").open(encoding="utf-8-sig")))
    rules = {}
    for row in rows:
        zone = int(row["zone"])
        rules[zone] = {
            "zone": zone,
            "q": int(row["q"]),
            "months": tuple(int(x) for x in row["months"].split("-")),
        }
    assert sorted(rules) == list(range(1, 16))
    assert all(rule["months"] == (4, 5, 6, 7) for rule in rules.values())
    return rules


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    common.OUT = OUT
    common.SIU_OUT = SIU_SUPPORT
    classes = np.load(common.CACHE / "class_2021.npy", mmap_mode="r")
    assert len(classes) == 10_390_773
    rules = read_final_rules()
    thresholds = common.build_fixed_thresholds(classes, rules)
    write_csv(OUT / "fixed_climatology_thresholds.csv", thresholds)

    products = common.materialize(classes, rules, thresholds)
    frozen = {
        "status": "FROZEN_BEFORE_2025_LABEL_READ",
        "mother_method": "FINAL_ZONE_ADAPTIVE",
        "rules": {str(k): {"q": v["q"], "months": v["months"]} for k, v in rules.items()},
        "baseline_years": common.BASE_YEARS,
        "test_year": 2025,
        "prediction_hashes": {str(y): common.sha256(path) for y, path in products.items()},
        "no_target_year_peer_distribution": True,
        "no_same_pixel_history": True,
    }
    common.write_json(OUT / "FROZEN_BEFORE_2025_EVALUATION.json", frozen)

    metrics = []
    for year in common.EVAL_YEARS:
        pred = np.load(products[year], mmap_mode="r")
        support = np.load(SIU_SUPPORT / f"support_{year}.npy", mmap_mode="r")
        y = np.load(common.CACHE / f"proxy_{year}.npy", mmap_mode="r")
        mask = support & (y != 255)
        row = common.score(y, pred, mask)
        row.update({
            "year": year,
            "method": "FINAL_SIU_NO_HV_FIXED_CLIMATOLOGY",
            "coverage": row["n"] / len(classes),
            "warning_pixels_all": int(np.count_nonzero(pred == 2)),
            "warning_area_km2_all": int(np.count_nonzero(pred == 2)) * common.PIXEL_AREA_KM2,
            "evaluated_warning_area_km2": (row["tp"] + row["fp"]) * common.PIXEL_AREA_KM2,
        })
        metrics.append(row)
    write_csv(OUT / "metrics.csv", metrics)

    final_rows = list(csv.DictReader((FINAL / "comparison_2025.csv").open(encoding="utf-8-sig")))
    full = next(r for r in final_rows if r["method"] == "ZONE_ADAPTIVE")
    no_hv = next(r for r in metrics if r["year"] == 2025)
    comparison = {
        "SIU_final_2025": {k: float(v) if k not in {"method"} and v != "" else v for k, v in full.items()},
        "SIU_final_no_HV_2025": no_hv,
        "precision_change_full_minus_no_hv": float(full["precision"]) - no_hv["precision"],
        "recall_change_full_minus_no_hv": float(full["recall"]) - no_hv["recall"],
        "fp_change_full_minus_no_hv": int(float(full["fp"])) - no_hv["fp"],
        "same_evaluation_mask": int(float(full["n"])) == no_hv["n"],
    }
    common.write_json(OUT / "FINAL_SIU_full_vs_no_HV_2025.json", comparison)
    common.write_json(OUT / "COMPLETE.json", {
        "status": "PASS",
        "correct_final_mother_method": True,
        "prediction_hashes_unchanged_after_evaluation": all(
            common.sha256(path) == frozen["prediction_hashes"][str(y)] for y, path in products.items()
        ),
    })
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

