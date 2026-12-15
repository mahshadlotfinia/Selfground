"""
analysis/paired_statistics.py
Created on December 8, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import numpy as np

from Inference.stats_utils import cluster_weights, weighted_auroc


def evaluation_groups(questions):
    identifiers = questions[["group_id", "dataset"]]
    if identifiers.isna().any().any():
        raise ValueError("An evaluation question is missing its group or dataset")
    groups, datasets = (identifiers[key].astype(str) for key in ("group_id", "dataset"))
    separator = "\x1f"
    if groups.str.contains(separator, regex=False).any() or datasets.str.contains(separator, regex=False).any():
        raise ValueError("Evaluation group and dataset identifiers must exclude the unit separator")
    return (groups + separator + datasets).to_numpy()


def centered_bootstrap_p(point, replicates):
    draws = np.asarray(replicates, dtype=float)
    draws = draws[np.isfinite(draws)]
    if not len(draws) or not np.isfinite(point):
        raise ValueError("A finite observed difference and bootstrap samples are required")
    extreme = np.abs(draws - point) >= abs(point) - 1e-12
    return float((1 + np.count_nonzero(extreme)) / (1 + len(draws)))


def paired_auroc_samples(labels, findings, groups, zero_shot, trained):
    y = np.asarray(labels)
    f = np.asarray(findings)
    probabilities = np.vstack([np.asarray(zero_shot), np.atleast_2d(trained)])
    if probabilities.shape[1] != len(y) or len(f) != len(y) or len(groups) != len(y):
        raise ValueError("Every score needs an aligned reference, finding and evaluation group")
    weights = cluster_weights(groups)
    out = {}
    for finding in np.unique(f):
        selected = f == finding
        w = np.vstack([np.ones(selected.sum()), weights[:, selected]])
        levels = np.asarray([weighted_auroc(y[selected], row[selected], w) for row in probabilities])
        out[finding] = levels[1:].mean(axis=0) - levels[0]
    return out
