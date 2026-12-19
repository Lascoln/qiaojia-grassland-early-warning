"""Helpers used by the archived fixed historical threshold baseline."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
OUT = PACKAGE / "run_output" / "fixed_baseline"
CACHE = PACKAGE / "inputs" / "cache"
SIU_OUT = PACKAGE / "inputs" / "candidates"
BASE_YEARS = (2019, 2020, 2021)
EVAL_YEARS = (2022, 2023, 2024, 2025)
MONTHS = (4, 5, 6, 7)
PIXEL_AREA_KM2 = 0.0001


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_ratio(a: int, b: int) -> float:
    return a / b if b else float("nan")


def score(y: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict:
    truth = y == 1
    high = pred == 2
    tp = int(np.count_nonzero(mask & truth & high))
    fp = int(np.count_nonzero(mask & ~truth & high))
    fn = int(np.count_nonzero(mask & truth & ~high))
    tn = int(np.count_nonzero(mask & ~truth & ~high))
    n = tp + fp + fn + tn
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    specificity = safe_ratio(tn, tn + fp)
    den = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": safe_ratio(tp + tn, n),
        "balanced_accuracy": (recall + specificity) / 2,
        "mcc": safe_ratio(tp * tn - fp * fn, den),
        "iou": safe_ratio(tp, tp + fp + fn),
        "npv": safe_ratio(tn, tn + fn),
    }


def load_month(year: int, month: int) -> np.ndarray:
    return np.load(CACHE / f"month_{year}_{month:02d}.npy", mmap_mode="r")


def build_fixed_thresholds(classes: np.ndarray, rules: dict[int, dict]) -> list[dict]:
    rows = []
    for zone in range(1, 16):
        ids = np.flatnonzero(classes == zone)
        assert len(ids) > 0
        q = rules[zone]["q"]
        for month in MONTHS:
            values = []
            for year in BASE_YEARS:
                x = np.asarray(load_month(year, month)[0, ids], dtype=np.float32)
                values.append(x[np.isfinite(x)])
            pooled = np.concatenate(values)
            assert len(pooled) >= 100
            threshold = float(np.percentile(pooled, q, method="linear"))
            rows.append({
                "zone": zone,
                "month": month,
                "q": q,
                "threshold": threshold,
                "baseline_valid_values": int(len(pooled)),
                "baseline_years": "2019-2021",
            })
    return rows


def materialize(classes: np.ndarray, rules: dict[int, dict], thresholds: list[dict]) -> dict[int, Path]:
    lookup = {(r["zone"], r["month"]): r["threshold"] for r in thresholds}
    zone_ids = {z: np.flatnonzero(classes == z) for z in range(1, 16)}
    products = {}
    for year in EVAL_YEARS:
        support = np.load(SIU_OUT / f"support_{year}.npy", mmap_mode="r")
        pred_path = OUT / f"prediction_no_hv_{year}.npy"
        pred = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.uint8, shape=(len(classes),))
        pred[:] = 255
        pred[support] = 0
        for zone, rule in rules.items():
            ids = zone_ids[zone]
            ids = ids[support[ids]]
            high = np.ones(len(ids), dtype=bool)
            for month in rule["months"]:
                values = np.asarray(load_month(year, month)[0, ids])
                high &= np.isfinite(values) & (values < lookup[zone, month])
            pred[ids[high]] = 2
        pred.flush()
        del pred
        products[year] = pred_path
    return products
