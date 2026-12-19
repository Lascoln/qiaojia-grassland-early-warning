"""X-means with MiniBatchKMeans over all eligible rows."""
from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score


EPS = 1e-12


def bic_from_sse(n: int, dimension: int, counts: np.ndarray, sse: float) -> float:
    counts = np.asarray(counts, np.int64)
    k = len(counts)
    if n <= k or k < 1 or np.any(counts <= 0):
        return float("-inf")
    variance = max(float(sse) / max(n - k, 1), EPS)
    log_likelihood = 0.0
    for value in counts:
        count = int(value)
        log_likelihood += (
            count * np.log(count) - count * np.log(n)
            - 0.5 * count * np.log(2.0 * np.pi)
            - 0.5 * count * dimension * np.log(variance)
            - 0.5 * (count - k)
        )
    parameters = (k - 1) + dimension * k + 1
    return float(log_likelihood - 0.5 * parameters * np.log(n))


def batches(n: int, size: int):
    for begin in range(0, n, size):
        yield begin, min(begin + size, n)


def partial_fit_all(X, model, epochs: int, batch_size: int, labels=None, cluster=None):
    fitted = False
    for _ in range(epochs):
        for begin, end in batches(len(X), batch_size):
            block = np.asarray(X[begin:end], np.float32)
            if labels is not None:
                selected = np.asarray(labels[begin:end]) == cluster
                if not selected.any():
                    continue
                block = block[selected]
            if len(block) < model.n_clusters and not fitted:
                continue
            model.partial_fit(block)
            fitted = True
    return fitted


def assign_and_sse(X, centers, labels, batch_size):
    counts = np.zeros(len(centers), np.int64)
    sse = 0.0
    for begin, end in batches(len(X), batch_size):
        block = np.asarray(X[begin:end], np.float32)
        distance = np.sum((block[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        local = np.argmin(distance, axis=1).astype(np.int16)
        labels[begin:end] = local
        counts += np.bincount(local, minlength=len(centers))
        sse += float(distance[np.arange(len(block)), local].sum(dtype=np.float64))
    labels.flush()
    return counts, sse


def split_model(X, labels, cluster, seed, epochs, batch_size):
    model = MiniBatchKMeans(
        n_clusters=2, init="k-means++", n_init=1, batch_size=batch_size,
        random_state=seed, reassignment_ratio=0.0, compute_labels=False,
    )
    if not partial_fit_all(X, model, epochs, batch_size, labels, cluster):
        return None
    parent_count = child_counts = None
    parent_sse = child_sse = 0.0
    parent_center_sum = np.zeros(X.shape[1], np.float64)
    child_counts = np.zeros(2, np.int64)
    for begin, end in batches(len(X), batch_size):
        mask = np.asarray(labels[begin:end]) == cluster
        if not mask.any(): continue
        block = np.asarray(X[begin:end], np.float32)[mask]
        parent_center_sum += block.sum(axis=0, dtype=np.float64)
        parent_count = (0 if parent_count is None else parent_count) + len(block)
    if not parent_count or parent_count < 4: return None
    parent_center = (parent_center_sum / parent_count).astype(np.float32)
    for begin, end in batches(len(X), batch_size):
        mask = np.asarray(labels[begin:end]) == cluster
        if not mask.any(): continue
        block = np.asarray(X[begin:end], np.float32)[mask]
        parent_sse += float(np.sum((block - parent_center) ** 2, dtype=np.float64))
        distance = np.sum((block[:, None, :] - model.cluster_centers_[None, :, :]) ** 2, axis=2)
        child = np.argmin(distance, axis=1)
        child_counts += np.bincount(child, minlength=2)
        child_sse += float(distance[np.arange(len(block)), child].sum(dtype=np.float64))
    parent_bic = bic_from_sse(parent_count, X.shape[1], np.array([parent_count]), parent_sse)
    child_bic = bic_from_sse(parent_count, X.shape[1], child_counts, child_sse)
    return {
        "centers": model.cluster_centers_.astype(np.float32),
        "gain": float(child_bic - parent_bic),
        "parent_bic": parent_bic, "child_bic": child_bic,
        "counts": child_counts.tolist(),
    }


def fit_xmeans_streaming(X, seed: int, cfg: dict):
    n, dimension = X.shape
    k_min, k_max = int(cfg["k_min"]), int(cfg["k_max"])
    batch_size = int(cfg.get("stream_batch_rows", 65536))
    initial_epochs = int(cfg.get("stream_initial_epochs", 4))
    split_epochs = int(cfg.get("stream_split_epochs", 3))
    refinement_epochs = int(cfg.get("stream_refinement_epochs", 2))
    label_path = Path(str(getattr(X, "filename", "xmeans"))).with_name("xmeans_labels_reusable.dat")
    labels = np.memmap(label_path, np.int16, "w+", shape=(n,))

    model = MiniBatchKMeans(
        n_clusters=k_min, init="k-means++", n_init=1, batch_size=batch_size,
        random_state=seed, reassignment_ratio=0.0, compute_labels=False,
    )
    if not partial_fit_all(X, model, initial_epochs, batch_size):
        raise RuntimeError("initial external-memory X-means fit failed")
    centers = model.cluster_centers_.astype(np.float32)
    counts, total_sse = assign_and_sse(X, centers, labels, batch_size)
    split_audit = []

    while len(centers) < k_max:
        proposals = []
        for cluster in range(len(centers)):
            proposal = split_model(
                X, labels, cluster, seed + len(centers) * 100 + cluster,
                split_epochs, batch_size,
            )
            if proposal is not None and proposal["gain"] > 0:
                proposals.append((proposal["gain"], cluster, proposal))
        if not proposals:
            break
        proposals.sort(reverse=True, key=lambda item: (item[0], -item[1]))
        accepted = {cluster: proposal for _, cluster, proposal in proposals[:k_max-len(centers)]}
        new_centers = []
        for cluster, center in enumerate(centers):
            if cluster in accepted:
                new_centers.extend(accepted[cluster]["centers"])
                split_audit.append({"from_k":len(centers), "cluster":cluster, **{
                    key:value for key,value in accepted[cluster].items() if key != "centers"
                }})
            else:
                new_centers.append(center)
        centers = np.asarray(new_centers, np.float32)
        refine = MiniBatchKMeans(
            n_clusters=len(centers), init=centers, n_init=1, batch_size=batch_size,
            random_state=seed + len(centers), reassignment_ratio=0.0,
            compute_labels=False,
        )
        partial_fit_all(X, refine, refinement_epochs, batch_size)
        centers = refine.cluster_centers_.astype(np.float32)
        counts, total_sse = assign_and_sse(X, centers, labels, batch_size)

    counts, total_sse = assign_and_sse(X, centers, labels, batch_size)
    global_bic = bic_from_sse(n, dimension, counts, total_sse)
    cap = min(int(cfg.get("silhouette_sample_rows", 5000)), n)
    rng = np.random.default_rng(seed)
    sample_index = np.sort(rng.choice(n, cap, replace=False))
    sample = np.asarray(X[sample_index], np.float32)
    sample_labels = np.asarray(labels[sample_index], np.int16)
    silhouette = float(silhouette_score(sample, sample_labels)) if len(np.unique(sample_labels)) > 1 else float("nan")
    result_labels = np.asarray(labels, np.int16).copy()
    del labels; gc.collect()
    try: os.remove(label_path)
    except OSError: pass
    audit = {
        "k": int(len(centers)), "bic": float(global_bic), "silhouette": silhouette,
        "minimum_cluster_samples": int(counts.min()), "maximum_cluster_samples": int(counts.max()),
        "cluster_counts": counts.astype(int).tolist(), "external_memory": True,
        "all_rows_each_fitting_epoch": True, "fit_rows": int(n),
        "initial_epochs": initial_epochs, "split_epochs": split_epochs,
        "refinement_epochs": refinement_epochs, "split_audit": split_audit,
    }
    return centers, result_labels, audit

