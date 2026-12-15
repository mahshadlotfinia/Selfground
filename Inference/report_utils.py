"""
Inference/report_utils.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from Inference.stats_utils import bh_fdr, bootstrap_summary, check_interval


UNITS = ("proportion", "difference")
BOUND = {"proportion": 1.0, "difference": 2.0}


def _finite(x) -> bool:
    return x is not None and np.isfinite(float(x))


def fmt_metric(x, bound: float = 1.0) -> float:
    if not _finite(x):
        return float("nan")
    x = float(x)
    if abs(x) > bound + 1e-9:
        raise ValueError(f"fmt_metric got {x}, outside [-{bound:g}, {bound:g}]: a caller already scaled it to percent.")
    return float(Decimal(repr(round(x, 10))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def metric_row(point, sd, lo, hi, n: int, unit: str, what: str, strict: bool = True) -> Dict:
    if unit not in UNITS:
        raise ValueError(f"{what}: unit {unit!r} is not one of {UNITS}")
    extra = {}
    if strict:
        check_interval(point, lo, hi, what)
    else:
        extra["mean_in_interval"] = bool(not all(_finite(v) for v in (point, lo, hi)) or lo - 1e-9 <= point <= hi + 1e-9)
    raw = {k: (float(v) if _finite(v) else float("nan")) for k, v in (("mean_raw", point), ("std_raw", sd), ("ci_low_raw", lo), ("ci_high_raw", hi))}
    b = BOUND[unit]
    return {"mean": fmt_metric(point, b), "std": fmt_metric(sd, b), "ci_low": fmt_metric(lo, b), "ci_high": fmt_metric(hi, b), **raw, "n": int(n), "unit": unit,
            **extra}


def metric_from_replicates(boot, n: int, unit: str, what: str, strict: bool = True) -> Dict:
    mean, sd, lo, hi, n_rep = bootstrap_summary(boot)
    return {**metric_row(mean, sd, lo, hi, n, unit, what, strict=strict), "n_replicates": int(n_rep)}


def add_fdr(df: pd.DataFrame, family_cols: Optional[List[str]] = None, p_col: str = "p_raw", out_col: str = "p_fdr") -> pd.DataFrame:
    df = df.copy()
    if p_col not in df.columns:
        return df
    df[out_col] = np.nan
    if family_cols:
        keys = df[family_cols].astype(object).where(df[family_cols].notna(), "")
        for _, idx in keys.groupby(family_cols).groups.items():
            df.loc[idx, out_col] = bh_fdr(df.loc[idx, p_col].to_numpy(dtype=float))
    else:
        df[out_col] = bh_fdr(df[p_col].to_numpy(dtype=float))
    df["significant_fdr05"] = df[out_col].apply(lambda q: bool(q < 0.05) if pd.notna(q) else False)
    return df
