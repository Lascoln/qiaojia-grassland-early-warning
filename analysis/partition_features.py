"""Feature definitions and singleton cleanup from the archived zone builder."""

from __future__ import annotations

import warnings
import numpy as np
from scipy import ndimage


MONTHS = (4, 5, 6, 7, 8, 9, 10)
EPS = np.float32(1e-6)

CURVE_NAMES = (
    [f"NDVI_SHAPE_{m}" for m in MONTHS]
    + [f"NDVI_MEAN_{m}" for m in MONTHS]
    + [f"NDVI_DELTA_{MONTHS[i]}_{MONTHS[i + 1]}" for i in range(6)]
    + ["NDVI_PEAK", "NDVI_AMPLITUDE", "NDVI_PEAK_TIMING", "VALID_MONTHS"]
)
ECO_NAMES = (
    [f"DEM_LEVEL_{i}" for i in range(1, 4)]
    + [f"SLOPE_LEVEL_{i}" for i in range(1, 4)]
    + [f"ASPECT_LEVEL_{i}" for i in range(1, 3)]
    + [f"FVC_LEVEL_{i}" for i in range(1, 5)]
)
FEATURE_NAMES = CURVE_NAMES + ECO_NAMES


def nan_stat(values, operation):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN")
        warnings.filterwarnings("ignore", "Mean of empty slice")
        if operation == "mean": return np.nanmean(values, axis=0).astype(np.float32)
        if operation == "std": return np.nanstd(values, axis=0).astype(np.float32)
        if operation == "max": return np.nanmax(values, axis=0).astype(np.float32)
        if operation == "min": return np.nanmin(values, axis=0).astype(np.float32)
    raise ValueError(operation)


def feature_tile(maximum, mean, count, dem, slope, aspect, soil, vegetation, cfg):
    center = nan_stat(maximum, "mean")
    spread = nan_stat(maximum, "std")
    spread = np.where(spread > EPS, spread, np.float32(1.0))
    shape = (maximum - center[None]) / spread[None]
    peak = nan_stat(maximum, "max")
    trough = nan_stat(maximum, "min")
    amplitude = peak - trough
    filled = np.where(np.isfinite(maximum), maximum, -np.inf)
    timing = np.argmax(filled, axis=0).astype(np.float32) / np.float32(len(MONTHS) - 1)
    timing[~np.isfinite(peak)] = np.nan
    delta = np.diff(maximum, axis=0)
    valid_months = np.sum((count > 0) & np.isfinite(maximum), axis=0).astype(np.float32)
    curve = np.moveaxis(np.stack([*shape, *mean, *delta, peak, amplitude, timing, valid_months]), 0, -1)

    fvc = np.clip((peak - soil) / (vegetation - soil), 0, 1).astype(np.float32)
    p = cfg["partition"]
    dem_level = 1 + np.digitize(dem, p["dem_breaks_m"], right=False)
    slope_level = 1 + np.digitize(slope, p["slope_breaks_deg"], right=False)
    fvc_level = 1 + np.digitize(fvc, p["fvc_breaks"], right=False)
    sunny = (aspect >= 135.0) & (aspect < 315.0)
    aspect_level = np.where(sunny, 1, 2).astype(np.int16)
    aspect_level[slope < 2.0] = 0
    eco = []
    for values, maximum_level in ((dem_level, 3), (slope_level, 3), (aspect_level, 2), (fvc_level, 4)):
        eco.extend((values == level).astype(np.float32) for level in range(1, maximum_level + 1))
    ecological = np.moveaxis(np.stack(eco), 0, -1)
    return np.concatenate([curve, ecological], axis=-1).astype(np.float32), valid_months, fvc


def standardize_weight_in_place(X, curve_count, cfg):
    fill = np.empty(X.shape[1], np.float32)
    center = np.empty(X.shape[1], np.float32)
    scale = np.empty(X.shape[1], np.float32)
    curve_weight = np.sqrt(float(cfg["partition"]["curve_group_weight"]) / curve_count)
    eco_weight = np.sqrt(float(cfg["partition"]["ecological_group_weight"]) / (X.shape[1] - curve_count))
    weights = np.r_[np.full(curve_count, curve_weight, np.float32),
                    np.full(X.shape[1] - curve_count, eco_weight, np.float32)]
    for column in range(X.shape[1]):
        values = X[:, column]
        finite = np.asarray(values[np.isfinite(values)], np.float32)
        fill[column] = np.median(finite) if finite.size else 0.0
        missing = ~np.isfinite(values)
        if missing.any(): values[missing] = fill[column]
        center[column] = np.mean(values, dtype=np.float64)
        scale[column] = np.std(values, dtype=np.float64)
        if not np.isfinite(scale[column]) or scale[column] <= EPS: scale[column] = 1.0
        values[:] = ((values - center[column]) / scale[column]) * weights[column]
    X.flush()
    return fill, center, scale, weights


def cleanup_singletons(zone, agreement):
    source = np.asarray(zone)
    cleaned = source.copy()
    changed = 0
    structure = np.ones((3, 3), np.uint8)
    for cluster in np.unique(source[source >= 0]):
        labels, count = ndimage.label(source == cluster, structure=structure)
        if not count: continue
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        rr, cc = np.nonzero((labels > 0) & (sizes[labels] == 1))
        for row, col in zip(rr.tolist(), cc.tolist()):
            near = source[max(0,row-1):row+2, max(0,col-1):col+2].ravel()
            near = near[(near >= 0) & (near != cluster)]
            if near.size:
                counts = np.bincount(near.astype(np.int64))
                replacement = int(np.argmax(counts))
                if int(counts[replacement]) >= agreement:
                    cleaned[row, col] = replacement; changed += 1
    return cleaned, changed
