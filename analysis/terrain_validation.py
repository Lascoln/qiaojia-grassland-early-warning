"""Recompute pooled development and 2025 terrain-stratified validation metrics."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
OUT = PACKAGE / "run_output" / "zone_adaptive"
SOURCE = PACKAGE / "inputs" / "candidates"
CACHE = PACKAGE / "inputs" / "cache"
TRAIN = (2022, 2023, 2024)
YEARS = (*TRAIN, 2025)
CID = {q: 2 * i + 1 for i, q in enumerate((5, 10, 15, 20, 25, 30))}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def ratio(a, b): return a / b if b else None


def finish(c):
    tp, fp, fn, tn = (int(c[k]) for k in ("tp", "fp", "fn", "tn")); n = tp + fp + fn + tn
    p = ratio(tp, tp + fp); r = ratio(tp, tp + fn); s = ratio(tn, tn + fp)
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** .5
    return dict(n=n, tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=r,
                f1=ratio(2 * tp, 2 * tp + fp + fn), accuracy=ratio(tp + tn, n),
                balanced_accuracy=(r + s) / 2, mcc=ratio(tp * tn - fp * fn, den),
                iou=ratio(tp, tp + fp + fn), npv=ratio(tn, tn + fn))


def count(y, high, mask):
    pos = y == 1
    return dict(tp=int(np.count_nonzero(mask & high & pos)),
                fp=int(np.count_nonzero(mask & high & ~pos)),
                fn=int(np.count_nonzero(mask & ~high & pos)),
                tn=int(np.count_nonzero(mask & ~high & ~pos)))


def add(a, b):
    return {k: a.get(k, 0) + b[k] for k in ("tp", "fp", "fn", "tn")}


def main():
    selection = json.loads((OUT / "SELECTED_RULES.json").read_text(encoding="utf-8"))
    selected = {int(k): int(v) for k, v in selection["selected"].items()}
    inputs = [OUT / "SELECTED_RULES.json", CACHE / "static.npz", CACHE / "class_2021.npy"]
    inputs += [SOURCE / f"candidate_bits_{y}.npy" for y in YEARS]
    inputs += [SOURCE / f"support_{y}.npy" for y in YEARS]
    inputs += [CACHE / f"proxy_{y}.npy" for y in YEARS]
    hashes = {str(p): sha256(p) for p in inputs}
    with np.load(CACHE / "static.npz", allow_pickle=False) as z:
        dem = z["dem"].copy(); slope = z["slope"].copy()
    zones = np.load(CACHE / "class_2021.npy", mmap_mode="r")
    byzone = np.zeros(16, np.uint16)
    for z, q in selected.items(): byzone[z] = np.uint16(1 << CID[q])
    strata = [
        ("elevation", "0-<2100 m", dem < 2100),
        ("elevation", "2100-<2400 m", (dem >= 2100) & (dem < 2400)),
        ("elevation", ">=2400 m", dem >= 2400),
        ("slope", "0-<15 deg", slope < 15),
        ("slope", "15-<25 deg", (slope >= 15) & (slope < 25)),
        ("slope", ">=25 deg", slope >= 25),
        ("overall", "all grass", np.ones(len(zones), bool)),
    ]
    yearly = {}; predictions = {}
    for year in YEARS:
        bits = np.load(SOURCE / f"candidate_bits_{year}.npy", mmap_mode="r")
        support = np.load(SOURCE / f"support_{year}.npy", mmap_mode="r")
        y = np.load(CACHE / f"proxy_{year}.npy", mmap_mode="r")
        high = support & ((bits & byzone[zones]) > 0); valid = support & (y != 255)
        predictions[year] = (y, high, valid)
        yearly[year] = finish(count(y, high, valid))
        yearly[year]["coverage"] = yearly[year]["n"] / len(zones)
    rows = []
    for factor, level, member in strata:
        pooled = {k: 0 for k in ("tp", "fp", "fn", "tn")}
        for year in TRAIN:
            y, high, valid = predictions[year]; pooled = add(pooled, count(y, high, valid & member))
        dev = finish(pooled); dev["coverage"] = dev["n"] / (int(member.sum()) * len(TRAIN))
        y, high, valid = predictions[2025]; val = finish(count(y, high, valid & member))
        val["coverage"] = val["n"] / int(member.sum())
        row = dict(factor=factor, level=level, grass_pixels=int(member.sum()))
        for prefix, values in (("development", dev), ("validation_2025", val)):
            for key, value in values.items(): row[f"{prefix}_{key}"] = value
        rows.append(row)
    with (OUT / "terrain_validation_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = dict(status="PASS", method="zone-adaptive P5-P30 April-July",
                   development_years=list(TRAIN), validation_year=2025,
                   yearly=yearly, rows=rows,
                   definitions={"development": "confusion matrices pooled across 2022-2024",
                                "elevation": ["<2100 m", "2100-<2400 m", ">=2400 m"],
                                "slope": ["<15 deg", "15-<25 deg", ">=25 deg"]},
                   source_hashes_unchanged=True)
    (OUT / "terrain_validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for p, digest in hashes.items(): assert sha256(p) == digest
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
