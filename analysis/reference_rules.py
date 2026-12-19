"""Reference routines for monthly warning candidates and peak-season FVC labels."""

from __future__ import annotations

import warnings

import numpy as np


PERCENTILES = (5, 10, 15, 20, 25, 30)
SOIL_NDVI = 0.5825081467628479
VEGETATION_NDVI = 0.8810009956359863


def target_month_cutoffs(target_max, historical_zones):
    """Calculate four monthly cutoffs using all valid target-year zone peers."""
    cutoffs = np.full((len(historical_zones), 16, 4, len(PERCENTILES)), np.nan)
    for r, zones in enumerate(historical_zones):
        for month, values in enumerate(target_max):
            finite = np.isfinite(values)
            for zone in range(1, 16):
                samples = values[(zones == zone) & finite]
                if samples.size >= 30:
                    cutoffs[r, zone, month] = np.percentile(
                        samples, PERCENTILES, method="linear"
                    )
    return cutoffs


def fractional_cover(ndvi, soil=SOIL_NDVI, vegetation=VEGETATION_NDVI):
    return np.clip((ndvi - soil) / (vegetation - soil), 0, 1)


def warning_candidates(
    target_max, target_mean, history_max, history_mean, historical_zones,
    fixed_zones, cutoffs,
):
    """Pack April–July candidates into bits and return the eligibility mask.

    Target arrays have shape (4, pixels). History arrays have shape
    (preceding years, 4, pixels). Compute cutoffs over the full study area
    before applying them to blocks of aligned pixels.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered")
        history_fvc = np.nanmedian(fractional_cover(history_max), axis=0)
        history_mean_ndvi = np.nanmedian(history_mean, axis=0)
    common = (
        np.isfinite(target_max) & np.isfinite(target_mean)
        & np.isfinite(history_fvc) & np.isfinite(history_mean_ndvi)
        & (history_mean_ndvi > 0)
    )
    eligible = np.zeros(target_max.shape[1], dtype=np.int16)
    supportive = np.zeros((target_max.shape[1], len(PERCENTILES)), dtype=np.int16)
    all_cutoffs_valid = np.ones(target_max.shape[1], dtype=bool)

    for r, zones in enumerate(historical_zones):
        thresholds = cutoffs[r, zones]
        valid_cutoffs = np.isfinite(thresholds).all(axis=2)
        qualified_months = common.T & np.isfinite(history_max[r].T) & valid_cutoffs
        qualified = (zones > 0) & (qualified_months.sum(axis=1) >= 3)
        eligible += qualified
        all_cutoffs_valid &= ~qualified | valid_cutoffs.all(axis=1)
        persistent = (target_max.T[:, :, None] < thresholds).all(axis=1)
        supportive += qualified[:, None] & persistent

    support = (
        (eligible >= 2) & (common.sum(axis=0) >= 3) & (fixed_zones > 0)
        & np.isfinite(target_max).all(axis=0) & all_cutoffs_valid
    )
    bits = np.zeros(target_max.shape[1], dtype=np.uint16)
    for j, votes in enumerate(supportive.T):
        triggered = support & (3 * votes >= 2 * eligible)
        bits[triggered] |= np.uint16(1 << (2 * j + 1))
    return bits, support


def peak_season_proxy(target_months, historical_months):
    """Derive labels from August–September maxima after freezing warnings.

    Target shape: (2, pixels). History shape: (preceding years, 2, pixels).
    """
    current = fractional_cover(np.fmax(*target_months))
    eligible = np.zeros_like(current, dtype=np.int16)
    supportive = np.zeros_like(current, dtype=np.int16)
    for months in historical_months:
        historical = fractional_cover(np.fmax(*months))
        valid = np.isfinite(current) & np.isfinite(historical) & (historical >= 0.2)
        decline = (historical - current) / np.maximum(historical, 1e-6)
        eligible += valid
        supportive += valid & (decline > 0.5)
    label = np.full(current.shape, 255, dtype=np.uint8)
    valid = eligible > 0
    label[valid] = 2 * supportive[valid] >= eligible[valid]
    return label
