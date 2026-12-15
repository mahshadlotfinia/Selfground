"""
Inference/stats_utils.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

N_BOOT = 1000
N_PERM = 1000
BOOT_SEED = 0

_DRAW_BLOCK = 100


def _is_missing(g) -> bool:
    if g is None:
        return True
    if isinstance(g, (float, np.floating)) and not np.isfinite(g):
        return True
    return str(g).strip().lower() in ("", "nan", "none", "<na>", "nat")


def cluster_index(groups: Sequence) -> Tuple[np.ndarray, np.ndarray]:
    groups = list(groups)
    missing = sum(1 for g in groups if _is_missing(g))
    if missing:
        raise ValueError(f"{missing} of {len(groups)} rows have no group id; the cluster bootstrap needs one for every row.")
    if not groups:
        raise ValueError("the cluster bootstrap got no rows.")
    keys = np.asarray([str(g) for g in groups], dtype=object)
    uniq, inverse = np.unique(keys, return_inverse=True)
    return uniq, np.asarray(inverse, dtype=np.int64).ravel()


def cluster_weights(groups: Sequence, n_boot: int = N_BOOT, seed: int = BOOT_SEED, dtype=np.float32) -> np.ndarray:
    _, inverse = cluster_index(groups)
    n_c = int(inverse.max()) + 1
    sizes = np.bincount(inverse, minlength=n_c)
    rng = np.random.RandomState(seed)
    out = np.empty((n_boot, inverse.size), dtype=dtype)
    for start in range(0, n_boot, _DRAW_BLOCK):
        k = min(_DRAW_BLOCK, n_boot - start)
        draws = rng.randint(0, n_c, size=(k, n_c))
        counts = np.bincount((draws + n_c * np.arange(k)[:, None]).ravel(), minlength=k * n_c).reshape(k, n_c)
        if np.dtype(dtype) == np.float32 and int((counts * sizes).sum(axis=1).max()) >= 2 ** 24:
            raise ValueError("a replicate has 2**24 rows or more, and float32 counts cannot sum them exactly; pass dtype=np.float64.")
        out[start:start + k] = counts[:, inverse]
    return out


def weighted_auroc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    from scipy import sparse
    y = np.asarray(labels, dtype=np.float64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    if y.size == 0 or y.size != s.size or w.shape[1] != y.size:
        raise ValueError(f"weighted_auroc got {y.size} labels, {s.size} scores, and weights of shape {w.shape}.")
    if not (np.all(np.isfinite(s)) and np.all((y == 0) | (y == 1))):
        raise ValueError("weighted_auroc needs finite scores and labels of 0 or 1; mask the other rows first.")
    _, grp = np.unique(s, return_inverse=True)
    grp = np.asarray(grp).ravel()
    groups = sparse.csr_matrix((np.ones(y.size), (np.arange(y.size), grp)), shape=(y.size, int(grp.max()) + 1))
    pos = np.asarray(groups.T @ (w * y).T).T
    neg = np.asarray(groups.T @ (w * (1.0 - y)).T).T
    below = np.cumsum(neg, axis=1) - neg
    num = (pos * (below + 0.5 * neg)).sum(axis=1)
    den = pos.sum(axis=1) * neg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def midrank_rows(mat: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(np.asarray(mat, dtype=float), method="average", axis=-1)


def auroc_batch(labels: np.ndarray, scores: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    yt = np.atleast_2d(np.asarray(labels, dtype=float))
    ys = np.atleast_2d(np.asarray(scores, dtype=float))
    n = yt.shape[1]
    if valid is not None:
        valid = np.atleast_2d(np.asarray(valid, dtype=bool))
        ys = np.where(valid, ys, -np.inf)
        yt = np.where(valid, yt, 0.0)
        n_valid = valid.sum(axis=1)
    else:
        n_valid = np.full(yt.shape[0], n)
    n_invalid = n - n_valid
    ranks = midrank_rows(ys)
    n_pos = yt.sum(axis=1)
    n_neg = n_valid - n_pos
    sum_pos = (ranks * yt).sum(axis=1) - n_pos * n_invalid
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    auc = np.asarray(auc, dtype=float)
    auc[(n_pos == 0) | (n_neg == 0)] = np.nan
    return auc


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=float).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    keep = np.isfinite(y) & np.isfinite(s)
    if not keep.any():
        return float("nan")
    return float(weighted_auroc(y[keep], s[keep], np.ones((1, int(keep.sum()))))[0])


def bootstrap_summary(boot: np.ndarray) -> Tuple[float, float, float, float, int]:
    b = np.asarray(boot, dtype=float).ravel()
    b = b[np.isfinite(b)]
    if b.size == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"), 0)
    sd = float(np.std(b, ddof=1)) if b.size > 1 else float("nan")
    return (float(np.mean(b)), sd, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(b.size))


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    out = p.copy()
    valid = np.where(np.isfinite(p))[0]
    m = len(valid)
    if m == 0:
        return out
    order = np.argsort(p[valid], kind="stable")
    adj = p[valid][order] * m / (np.arange(m, dtype=float) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.minimum(adj, 1.0)
    back = np.empty(m, dtype=float)
    back[order] = adj
    out[valid] = back
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    from scipy.stats import spearmanr
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    n = int(keep.sum())
    if n < 3 or np.ptp(a[keep]) == 0 or np.ptp(b[keep]) == 0:
        return (float("nan"), float("nan"), n)
    rho, p = spearmanr(a[keep], b[keep])
    return (float(rho), float(p), n)


def check_interval(point: float, lo: float, hi: float, what: str) -> None:
    vals = (point, lo, hi)
    if not all(v is not None and np.isfinite(v) for v in vals):
        return
    tol = 1e-9 * max(1.0, abs(point), abs(lo), abs(hi))
    if not (lo - tol <= point <= hi + tol):
        raise ValueError(f"{what}: the interval [{lo}, {hi}] does not contain its point estimate {point}.")


def weighted_rate(values: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> Tuple[float, np.ndarray]:
    m = np.asarray(mask, dtype=bool)
    v = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(v[m])):
        raise ValueError("weighted_rate needs a finite value on every row of the mask.")
    v, mf = np.where(m, v, 0.0), m.astype(np.float64)
    point = float(v.sum() / mf.sum()) if mf.sum() > 0 else float("nan")
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    den = w @ mf
    with np.errstate(invalid="ignore", divide="ignore"):
        return point, np.where(den > 0, (w @ v) / np.where(den > 0, den, 1.0), np.nan)


def _sign_flip_p(m: np.ndarray, t: int) -> float:
    from scipy.special import logsumexp
    total = int(m.sum())
    logd = np.full(2 * total + 1, -np.inf)
    logd[total] = 0.0
    for mk in m.astype(int):
        up, dn = np.full_like(logd, -np.inf), np.full_like(logd, -np.inf)
        up[mk:], dn[:-mk] = logd[:-mk], logd[mk:]
        logd = np.logaddexp(up, dn) + np.log(0.5)
    tail = logd[np.abs(np.arange(-total, total + 1)) >= abs(t)]
    return float(min(1.0, np.exp(logsumexp(tail))))


def exact_sign_flip(d: Sequence[int], groups: Sequence) -> Dict:
    d = np.asarray(d, dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.any(np.abs(d - np.rint(d)) > 1e-9):
        raise ValueError("exact_sign_flip needs an integer difference on every row.")
    d = np.rint(d).astype(np.int64)
    _, inverse = cluster_index(groups)
    if inverse.size != d.size:
        raise ValueError(f"exact_sign_flip got {inverse.size} group ids for {d.size} rows.")
    sums = np.bincount(inverse, weights=d.astype(np.float64)).round().astype(np.int64)
    nonzero = np.bincount(inverse, weights=(d != 0).astype(np.float64))
    mcnemar = bool(np.all(np.abs(d) <= 1) and np.all(nonzero <= 1))
    out = {"test": "exact_mcnemar" if mcnemar else "exact_group_sign_flip", "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum())}
    sums = sums[sums != 0]
    return {**out, "p_raw": _sign_flip_p(np.abs(sums), int(sums.sum())) if sums.size else 1.0}


def pearson(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    from scipy.stats import pearsonr
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    n = int(keep.sum())
    if n < 3 or np.ptp(a[keep]) == 0 or np.ptp(b[keep]) == 0:
        return (float("nan"), float("nan"), n)
    r, p = pearsonr(a[keep], b[keep])
    return (float(r), float(p), n)


def sens_at_spec_rows(labels: np.ndarray, scores: np.ndarray, spec: float) -> np.ndarray:
    y = np.asarray(labels).ravel()
    s = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    neg, pos = s[:, y == 0], s[:, y == 1]
    if neg.shape[1] == 0 or pos.shape[1] == 0:
        return np.full(s.shape[0], np.nan)
    k = int(np.floor((1.0 - spec) * neg.shape[1] + 1e-9))
    if k >= neg.shape[1]:
        return np.ones(s.shape[0])
    thr = -np.sort(-neg, axis=1)[:, k]
    return np.mean(pos > thr[:, None], axis=1)


def weighted_sens_at_spec(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray, spec: float) -> np.ndarray:
    y = np.asarray(labels).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    neg_s, wn, wp = s[y == 0], w[:, y == 0], w[:, y == 1]
    order = np.argsort(-neg_s, kind="stable")
    neg_s, wn = neg_s[order], wn[:, order]
    n_neg, n_pos = wn.sum(axis=1), wp.sum(axis=1)
    out = np.full(w.shape[0], np.nan)
    if neg_s.size == 0 or wp.shape[1] == 0:
        return out
    k = np.floor((1.0 - spec) * n_neg + 1e-9)
    first = np.argmax(np.cumsum(wn, axis=1) >= (k + 1)[:, None], axis=1)
    thr = neg_s[first]
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = (wp * (s[y == 1][None, :] > thr[:, None])).sum(axis=1) / n_pos
    out = np.where(k >= n_neg, 1.0, sens)
    return np.where((n_neg > 0) & (n_pos > 0), out, np.nan)
