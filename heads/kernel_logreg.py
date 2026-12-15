"""
heads/kernel_logreg.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np


P_CLIP = 1e-4


class FitFailure(Exception):
    pass


def answer_logit(p_yes: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p_yes, dtype=np.float64), P_CLIP, 1.0 - P_CLIP)
    return np.log(p / (1.0 - p))


def _objective(f: np.ndarray, t: np.ndarray, penalty: float, C: float) -> float:
    return float(penalty + C * np.sum(np.logaddexp(0.0, f) - t * f))


def _probs(f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    e = np.exp(-np.abs(f))
    return np.where(f >= 0, 1.0 / (1.0 + e), e / (1.0 + e)), e / (1.0 + e) ** 2


def _solve(M: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        step = np.linalg.solve(M, rhs)
        if np.all(np.isfinite(step)):
            return step
    except np.linalg.LinAlgError:
        pass
    return np.linalg.lstsq(M, rhs, rcond=None)[0]


def _line_search(trial, J: float):
    scale = 1.0
    for _ in range(41):
        result = trial(scale)
        if result[3] <= J + 1e-12 * abs(J):
            return result
        scale *= 0.5
    return None


def fit_kernel(K: np.ndarray, t: np.ndarray, C: float, init: Optional[Tuple[np.ndarray, float]] = None, tol: float = 1e-9,
               max_iter: int = 100) -> Tuple[np.ndarray, float]:
    t = np.asarray(t, dtype=np.float64)
    n = t.size
    if t.min() == t.max():
        raise FitFailure(f"the training sample has one class ({int(t[0])}) in all {n} rows")
    a, b = np.zeros(n), float(np.log(t.mean() / (1.0 - t.mean())))
    f = np.full(n, b)
    J = _objective(f, t, 0.0, C)
    if init is not None:
        a_w, b_w = np.array(init[0], dtype=np.float64), float(init[1])
        Ka = K @ a_w
        J_w = _objective(Ka + b_w, t, 0.5 * float(a_w @ Ka), C)
        if J_w < J:
            a, b, f, J = a_w, b_w, Ka + b_w, J_w
    M, rhs = np.empty((n + 1, n + 1)), np.empty(n + 1)
    for _ in range(max_iter):
        p, w = _probs(f)
        r = p - t
        rhs[:n], rhs[n] = a + C * r, r.sum()
        if np.abs(rhs[:n]).max() < tol and abs(C * rhs[n]) < tol:
            return a, b
        np.multiply((C * w)[:, None], K, out=M[:n, :n])
        M[np.arange(n), np.arange(n)] += 1.0
        M[:n, n] = C * w
        M[n, :n] = w @ K
        M[n, n] = w.sum()
        step = _solve(M, -rhs)

        def trial(scale: float):
            a_new, b_new = a + scale * step[:n], b + scale * step[n]
            Ka = K @ a_new
            return a_new, b_new, Ka + b_new, _objective(Ka + b_new, t, 0.5 * float(a_new @ Ka), C)
        result = _line_search(trial, J)
        if result is None:
            raise FitFailure("no step along the Newton direction lowers the objective")
        a, b, f, J = result
    raise FitFailure(f"Newton steps did not converge in {max_iter} iterations")


def fit_primal(X: np.ndarray, t: np.ndarray, C: float, tol: float = 1e-9, max_iter: int = 100) -> Tuple[np.ndarray, float]:
    X, t = np.asarray(X, dtype=np.float64), np.asarray(t, dtype=np.float64)
    n, k = X.shape
    if t.min() == t.max():
        raise FitFailure(f"the training sample has one class ({int(t[0])}) in all {n} rows")
    w, b = np.zeros(k), float(np.log(t.mean() / (1.0 - t.mean())))
    f = X @ w + b
    J = _objective(f, t, 0.0, C)
    for _ in range(max_iter):
        p, v = _probs(f)
        r = p - t
        grad = np.append(w + C * (X.T @ r), C * r.sum())
        if np.abs(grad).max() < tol:
            return w, b
        Xv = X * v[:, None]
        H = np.zeros((k + 1, k + 1))
        H[:k, :k] = np.eye(k) + C * (X.T @ Xv)
        H[:k, k] = H[k, :k] = C * Xv.sum(axis=0)
        H[k, k] = C * v.sum()
        step = _solve(H, -grad)

        def trial(scale: float):
            w_new, b_new = w + scale * step[:k], b + scale * step[k]
            return w_new, b_new, X @ w_new + b_new, _objective(X @ w_new + b_new, t, 0.5 * float(w_new @ w_new), C)
        result = _line_search(trial, J)
        if result is None:
            raise FitFailure("no step along the Newton direction lowers the objective")
        w, b, f, J = result
    raise FitFailure(f"Newton steps did not converge in {max_iter} iterations")


def _standardize(train: np.ndarray, *others: np.ndarray) -> List[np.ndarray]:
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return [(x - mu) / sd for x in (train,) + others]


def out_of_fold(K: np.ndarray, t: np.ndarray, folds: Sequence[Tuple[np.ndarray, np.ndarray]], C: float,
                init: Optional[Tuple[np.ndarray, float]] = None) -> np.ndarray:
    out = np.full(t.size, np.nan)
    for tr, te in folds:
        a, b = fit_kernel(K[np.ix_(tr, tr)], t[tr], C, init=(init[0][tr], init[1]) if init is not None else None)
        out[te] = K[np.ix_(te, tr)] @ a + b
    return out


def head_and_fused(K_ll: np.ndarray, K_tl: np.ndarray, t: np.ndarray, logit_l: np.ndarray, logit_t: np.ndarray,
                   folds: Sequence[Tuple[np.ndarray, np.ndarray]], head_C: float, fuse_C: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    a, b = fit_kernel(K_ll, t, head_C)
    head_t = K_tl @ a + b
    try:
        oof = out_of_fold(K_ll, t, folds, head_C, init=(a, b))
    except FitFailure:
        return head_t, None
    train, test = _standardize(np.column_stack([logit_l, oof]), np.column_stack([logit_t, head_t]))
    w, c = fit_primal(train, t, fuse_C)
    return head_t, test @ w + c


def nested_fused(K_ll: np.ndarray, t: np.ndarray, logit_l: np.ndarray, groups: np.ndarray, folds: Sequence[Tuple[np.ndarray, np.ndarray]], head_C: float,
                 fuse_C: float, seed: int) -> Optional[np.ndarray]:
    out = np.full(t.size, np.nan)
    for tr, te in folds:
        inner = group_folds(t[tr], groups[tr], seed)
        if inner is None:
            return None
        try:
            _, fused = head_and_fused(K_ll[np.ix_(tr, tr)], K_ll[np.ix_(te, tr)], t[tr], logit_l[tr], logit_l[te], inner, head_C, fuse_C)
        except FitFailure:
            return None
        if fused is None:
            return None
        out[te] = fused
    return out


def group_folds(t: np.ndarray, groups: np.ndarray, seed: int, n_splits: int = 5) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
    t = np.asarray(t, dtype=np.float64)
    codes, inv = np.unique(np.asarray(groups), return_inverse=True)
    inv = np.ravel(inv)
    k = min(n_splits, codes.size)
    if k < 2:
        return None
    pos = np.bincount(inv, weights=t, minlength=codes.size)
    size = np.bincount(inv, minlength=codes.size).astype(np.float64)
    neg = size - pos
    order = np.random.RandomState(int(seed)).permutation(codes.size)
    order = order[np.argsort(-size[order], kind="stable")]
    share = np.array([max(pos.sum(), 1.0), max(neg.sum(), 1.0)]) / k
    load = np.zeros((k, 2))
    assign = np.empty(codes.size, dtype=np.int64)
    for g in order:
        after = load + np.array([pos[g], neg[g]])
        cost = ((after / share) ** 2).sum(axis=1) - ((load / share) ** 2).sum(axis=1)
        f = int(np.argmin(cost + 1e-9 * load.sum(axis=1)))
        assign[g] = f
        load[f] += (pos[g], neg[g])
    rows = assign[inv]
    folds = [(np.flatnonzero(rows != f), np.flatnonzero(rows == f)) for f in range(k)]
    if any(te.size == 0 or np.unique(t[tr]).size < 2 for tr, te in folds):
        return None
    return folds


def sens_at_spec(t: np.ndarray, s: np.ndarray, spec: float) -> float:
    t, s = np.asarray(t), np.asarray(s, dtype=np.float64)
    neg, pos = np.sort(s[t == 0])[::-1], s[t == 1]
    if neg.size == 0 or pos.size == 0:
        return float("nan")
    k = int(np.floor((1.0 - spec) * neg.size + 1e-9))
    if k >= neg.size:
        return 1.0
    return float(np.mean(pos > neg[k]))
