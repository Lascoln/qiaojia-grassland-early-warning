"""Select thresholds on 2022–2024 data, then evaluate the frozen 2025 warnings."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage
from scipy.optimize import Bounds, LinearConstraint, milp

PACKAGE = Path(__file__).resolve().parents[1]
OUT = PACKAGE / "run_output" / "zone_adaptive"
SOURCE = PACKAGE / "inputs" / "candidates"
CACHE = PACKAGE / "inputs" / "cache"
TRAIN = (2022, 2023, 2024)
YEARS = (*TRAIN, 2025)
ZONES = tuple(range(1, 16))
QS = (5, 10, 15, 20, 25, 30)
CID = {q: 2 * i + 1 for i, q in enumerate(QS)}  # fixed April-July candidates
POOLED_TARGETS = (0.85, 0.84, 0.83, 0.82, 0.81, 0.80)
ANNUAL_FLOOR = 0.80


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def ratio(a, b): return a / b if b else None


def metric(y, high, mask):
    pos = y == 1
    tp = int(np.count_nonzero(mask & high & pos)); fp = int(np.count_nonzero(mask & high & ~pos))
    fn = int(np.count_nonzero(mask & ~high & pos)); tn = int(np.count_nonzero(mask & ~high & ~pos))
    n = tp + fp + fn + tn
    p = ratio(tp, tp + fp); r = ratio(tp, tp + fn); s = ratio(tn, tn + fp)
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** .5
    return dict(n=n, tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=r,
                f1=ratio(2 * tp, 2 * tp + fp + fn), accuracy=ratio(tp + tn, n),
                balanced_accuracy=(r + s) / 2, mcc=ratio(tp * tn - fp * fn, den),
                iou=ratio(tp, tp + fp + fn), npv=ratio(tn, tn + fn))


def option_table():
    raw = read_csv(SOURCE / "training_candidates.csv")
    rows = []
    for r in raw:
        if int(r["zone"]) in ZONES and int(r["id"]) in CID.values():
            rows.append(dict(year=int(r["year"]), zone=int(r["zone"]), q=int(r["q"]),
                             tp=int(r["tp"]), fp=int(r["fp"]), fn=int(r["fn"]), tn=int(r["tn"])))
    assert len(rows) == len(TRAIN) * len(ZONES) * len(QS)
    assert {(r["year"], r["zone"], r["q"]) for r in rows} == {
        (y, z, q) for y in TRAIN for z in ZONES for q in QS}
    return rows


def solve(rows):
    keys = [(z, q) for z in ZONES for q in QS]; kidx = {k: i for i, k in enumerate(keys)}
    tp = np.zeros(len(keys)); fp = np.zeros(len(keys)); alerts = np.zeros(len(keys))
    yearly = {y: (np.zeros(len(keys)), np.zeros(len(keys))) for y in TRAIN}
    for r in rows:
        i = kidx[r["zone"], r["q"]]
        tp[i] += r["tp"]; fp[i] += r["fp"]; alerts[i] += r["tp"] + r["fp"]
        yearly[r["year"]][0][i] = r["tp"]; yearly[r["year"]][1][i] = r["fp"]
    constraints = []
    aeq = np.zeros((len(ZONES), len(keys)))
    for j, z in enumerate(ZONES):
        for q in QS: aeq[j, kidx[z, q]] = 1
    constraints.append(LinearConstraint(aeq, np.ones(len(ZONES)), np.ones(len(ZONES))))
    for y in TRAIN:
        yt, yf = yearly[y]
        score = (1 - ANNUAL_FLOOR) * yt - ANNUAL_FLOOR * yf
        constraints.append(LinearConstraint(score[None, :], [0], [np.inf]))
    result = None; used_target = None
    for target in POOLED_TARGETS:
        pooled_score = (1 - target) * tp - target * fp
        trial = milp(c=-alerts, integrality=np.ones(len(keys)), bounds=Bounds(0, 1),
                     constraints=constraints + [LinearConstraint(pooled_score[None, :], [0], [np.inf])],
                     options={"time_limit": 60, "mip_rel_gap": 0.0})
        if trial.success:
            result = trial; used_target = target; break
    assert result is not None
    selected = {z: q for (z, q), value in zip(keys, result.x) if value > .5}
    assert set(selected) == set(ZONES)
    return selected, used_target, result, keys


def make_high(bits, support, zones, selected):
    byzone = np.zeros(16, np.uint16)
    for z, q in selected.items(): byzone[z] = np.uint16(1 << CID[q])
    return support & ((bits & byzone[zones]) > 0)


def write_tif(vector, idx, path):
    template = SOURCE / "Ren_Continuous_2025_10m.tif"
    with rasterio.open(template) as src:
        profile = src.profile.copy(); width, height = src.width, src.height
    profile.update(count=1, dtype="uint8", nodata=255, compress="deflate", tiled=True,
                   blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", **profile) as dst:
        dst.set_band_description(1, "REN_ZONE_ADAPTIVE_P5_P30_APR_JUL")
        dst.update_tags(codes="0=not_triggered_not_confirmed_healthy;2=warning;255=unavailable",
                        selection="training-only zone threshold; P5-P30 step5; area-max under precision constraints",
                        proxy_not_field_truth="true")
        for row in range(0, height, 256):
            hh = min(256, height - row); start = row * width; stop = (row + hh) * width
            lo, hi = np.searchsorted(idx, [start, stop]); block = np.full(hh * width, 255, np.uint8)
            block[idx[lo:hi] - start] = vector[lo:hi]
            dst.write(block.reshape(hh, width), 1, window=Window(0, row, width, hh))


def urgency(pred_tif, out_tif):
    with rasterio.open(pred_tif) as src: p = src.read(1); profile = src.profile.copy()
    high = p == 2
    labels, n = ndimage.label(high, structure=np.ones((3, 3), np.uint8))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:].astype(np.int64); area_mu = sizes * .15
    patch_code = np.where(area_mu < 50, 2, np.where(area_mu < 100, 3, 4)).astype(np.uint8)
    lookup = np.zeros(n + 1, np.uint8); lookup[1:] = patch_code
    out = np.full(p.shape, 255, np.uint8); out[p == 0] = 0; out[high] = lookup[labels[high]]
    profile.update(count=1, dtype="uint8", nodata=255, compress="lzw", tiled=True,
                   blockxsize=256, blockysize=256)
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(out, 1); dst.set_band_description(1, "ZONE_ADAPTIVE_RESTORATION_URGENCY")
        dst.update_tags(CODE_0="not triggered", CODE_2="low <50 mu", CODE_3="medium 50-<100 mu",
                        CODE_4="high >=100 mu", CODE_255="unavailable/outside", CONNECTIVITY="8-neighbour")
    rows = []
    for code, name in ((2, "low"), (3, "medium"), (4, "high")):
        choose = patch_code == code; pixels = int(sizes[choose].sum())
        rows.append(dict(level=name, patch_count=int(choose.sum()), pixels=pixels,
                         area_km2=pixels / 10000, area_mu=pixels * .15,
                         percent_warning=ratio(pixels, int(high.sum())) * 100))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = [SOURCE / "training_candidates.csv", CACHE / "static.npz", CACHE / "class_2021.npy",
              SOURCE / "Ren_Continuous_2025_10m.tif"]
    inputs += [SOURCE / f"candidate_bits_{y}.npy" for y in YEARS]
    inputs += [SOURCE / f"support_{y}.npy" for y in YEARS]
    inputs += [CACHE / f"proxy_{y}.npy" for y in TRAIN]
    hashes = {str(p): sha256(p) for p in inputs}
    with np.load(CACHE / "static.npz", allow_pickle=False) as z: idx = z["idx"].copy()
    zones = np.load(CACHE / "class_2021.npy", mmap_mode="r")
    assert len(idx) == len(zones) == 10390773 and set(np.unique(zones)) <= set(range(16))
    opt_rows = option_table(); selected, target, solution, keys = solve(opt_rows)

    rule_rows = []
    for z in ZONES:
        q = selected[z]; rr = [r for r in opt_rows if r["zone"] == z and r["q"] == q]
        tp = sum(r["tp"] for r in rr); fp = sum(r["fp"] for r in rr)
        rule_rows.append(dict(zone=z, selected_threshold=f"P{q}", q=q, months="4-5-6-7",
                              training_tp=tp, training_fp=fp, training_warning_pixels=tp + fp,
                              training_pooled_precision=ratio(tp, tp + fp),
                              zone_grass_pixels=int(np.count_nonzero(zones == z)),
                              zone_grass_percent=float(np.count_nonzero(zones == z) / len(zones) * 100)))
    write_csv(OUT / "selected_zone_thresholds.csv", rule_rows)
    selection = dict(status="FROZEN_BEFORE_2025_LABEL", training_years=list(TRAIN), zones=list(ZONES),
                     candidates=list(QS), step=5, months=[4, 5, 6, 7], pooled_precision_target=target,
                     annual_precision_floor=ANNUAL_FLOOR, objective="maximize total training warning pixels",
                     selected={str(k): v for k, v in selected.items()}, milp_status=solution.message,
                     test_2025_used_for_selection=False)
    save_json(OUT / "SELECTED_RULES.json", selection)

    vectors = {}; train_rows = []
    for year in YEARS:
        bits = np.load(SOURCE / f"candidate_bits_{year}.npy", mmap_mode="r")
        support = np.load(SOURCE / f"support_{year}.npy", mmap_mode="r")
        high = make_high(bits, support, zones, selected)
        vector = np.full(len(idx), 255, np.uint8); vector[support] = 0; vector[high] = 2
        vectors[year] = vector
        if year in TRAIN:
            y = np.load(CACHE / f"proxy_{year}.npy", mmap_mode="r"); m = metric(y, high, support & (y != 255))
            train_rows.append(dict(year=year, method="ZONE_ADAPTIVE", **m, coverage=m["n"] / len(idx),
                                   warning_area_km2=float(high.sum() / 10000)))
    freeze_items = [OUT / "SELECTED_RULES.json"]
    freeze_hashes = {str(p): sha256(p) for p in freeze_items}
    prediction_hash = hashlib.sha256(vectors[2025].tobytes()).hexdigest()
    save_json(OUT / "FROZEN_BEFORE_2025_EVALUATION.json", dict(status="FROZEN", rules_hashes=freeze_hashes,
              prediction_2025_sha256=prediction_hash, test_label_loaded=False))

    # Load the 2025 proxy labels after recording the prediction hash.
    proxy_2025 = CACHE / "proxy_2025.npy"; hashes[str(proxy_2025)] = sha256(proxy_2025)
    y25 = np.load(proxy_2025, mmap_mode="r"); support25 = np.load(SOURCE / "support_2025.npy", mmap_mode="r")
    high25 = vectors[2025] == 2; m25 = metric(y25, high25, support25 & (y25 != 255))
    result25 = dict(year=2025, method="ZONE_ADAPTIVE", **m25, coverage=m25["n"] / len(idx),
                    evaluated_warning_area_km2=(m25["tp"] + m25["fp"]) / 10000,
                    full_warning_area_km2=float(high25.sum() / 10000), warning_pixels=int(high25.sum()))
    write_csv(OUT / "training_metrics.csv", train_rows)

    # Use the same evaluation mask for all percentile candidates.
    comparison = []
    bits25 = np.load(SOURCE / "candidate_bits_2025.npy", mmap_mode="r")
    for q in QS:
        high = support25 & ((bits25 & np.uint16(1 << CID[q])) > 0)
        m = metric(y25, high, support25 & (y25 != 255))
        comparison.append(dict(method=f"FIXED_P{q}", **m, coverage=m["n"] / len(idx),
                               evaluated_warning_area_km2=(m["tp"] + m["fp"]) / 10000,
                               full_warning_area_km2=float(high.sum() / 10000)))
    comparison.append(result25.copy()); write_csv(OUT / "comparison_2025.csv", comparison)
    strata = []
    for z in ZONES:
        mask = support25 & (y25 != 255) & (zones == z); m = metric(y25, high25, mask)
        strata.append(dict(zone=z, selected_threshold=f"P{selected[z]}", **m,
                           coverage=ratio(m["n"], int(np.count_nonzero(zones == z))),
                           warning_area_km2=(m["tp"] + m["fp"]) / 10000))
    write_csv(OUT / "stratified_2025.csv", strata)
    pred_tif = OUT / "Ren_ZoneAdaptive_P5_P30_2025_10m.tif"; write_tif(vectors[2025], idx, pred_tif)
    urgency_rows = urgency(pred_tif, OUT / "Ren_ZoneAdaptive_P5_P30_2025_Urgency_10m.tif")
    write_csv(OUT / "urgency_2025.csv", urgency_rows)

    pooled_tp = sum(r["tp"] for r in train_rows); pooled_fp = sum(r["fp"] for r in train_rows)
    summary = dict(status="PASS", method="zone-adaptive P5-P30, step5, April-July AND",
                   selected_thresholds={str(k): f"P{v}" for k, v in selected.items()},
                   training_pooled_precision=ratio(pooled_tp, pooled_tp + pooled_fp),
                   training_year_precision={str(r["year"]): r["precision"] for r in train_rows},
                   precision_constraints={"pooled_target": target, "annual_floor": ANNUAL_FLOOR},
                   objective="maximum warning area under training precision constraints",
                   result_2025=result25, urgency_2025=urgency_rows,
                   caveat="Retrospective proxy-label evaluation, not a new independent blind test or field truth.")
    save_json(OUT / "SUMMARY.json", summary); save_json(OUT / "SOURCE_HASHES.json", hashes)
    for p, digest in hashes.items(): assert sha256(p) == digest
    assert hashlib.sha256(vectors[2025].tobytes()).hexdigest() == prediction_hash
    with rasterio.open(pred_tif) as ds:
        a = ds.read(1); assert ds.crs.to_epsg() == 32648 and ds.res == (10.0, 10.0)
        assert int(np.count_nonzero(a == 2)) == result25["warning_pixels"]
    save_json(OUT / "QA.json", dict(status="PASS", sources_unchanged=True, selection_training_only=True,
              prediction_frozen_before_2025_label=True, exact_raster_recount=True, all_native_pixels=True,
              no_sampling=True, no_rf=True, zones=15, q_range=[5, 30], q_step=5, months=[4, 5, 6, 7]))
    lines = ["# 分区自适应P5—P30实验", "", "各分区仅用2022—2024年选择阈值；2025不参与选参。",
             f"训练期合并Precision约束目标：{target:.0%}；各训练年Precision下限：{ANNUAL_FLOOR:.0%}。",
             "目标是在上述约束下最大化预警面积。", "",
             "| 2025方法 | Precision | Recall | F1 | Balanced Accuracy | MCC | 全图预警面积km² |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in comparison:
        lines.append(f"| {r['method']} | {r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | {r['balanced_accuracy']:.2%} | {r['mcc']:.4f} | {r['full_warning_area_km2']:.4f} |")
    lines += ["", "2025属于回溯代理标签评价，不是新的独立盲测；未触发预警不代表确认健康。"]
    (OUT / "实验总结.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()


