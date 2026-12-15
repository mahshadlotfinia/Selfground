"""
analysis/manuscript_estimates.py
Created on December 8, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

REPORTED = {
    "e8_indications": ("indications", lambda t: (t.quantity == "yes_share_change_indication_trained_minus_frozen") & (t.reference == "negative") & (t.findings == "all")),
    "e10_benchmarks": ("benchmarks", lambda t: t.quantity == "accuracy_trained_minus_frozen"),
    "e11_readers": ("radiologist questions", lambda t: t.quantity == "accuracy_trained_minus_frozen"),
    "e9_tasks": ("retention term", lambda t: (t.setting == "C9b") & (t.task == "benchmarks") & (t.quantity == "main_minus_setting")),
}


def _clear(table):
    if "p_fdr" in table.columns:
        table["p_fdr"] = np.nan
    if "significant_fdr05" in table.columns:
        table["significant_fdr05"] = False
    return table


def _adjust(table, rows, family):
    p = table.loc[rows, "p_raw"].to_numpy(dtype=float)
    if not len(p) or not np.isfinite(p).all():
        raise ValueError(f"The family {family} needs a p-value for each of its {len(p)} tests")
    table.loc[rows, "p_fdr"] = false_discovery_control(p)
    table.loc[rows, "significant_fdr05"] = table.loc[rows, "p_fdr"] < 0.05
    table.loc[rows, "family"] = family
    return table


def estimates(table, name, directory):
    directory = Path(directory)
    if name == "e7_swap_following":
        rows = pd.read_csv(directory / "replacement_by_shown_group.csv").rename(columns={
            "model": "backbone", "mean": "mean_raw", "sd": "std_raw", "lower": "ci_low_raw", "upper": "ci_high_raw", "p_adjusted": "p_fdr"})
        rows["condition"] = "swap_" + rows.condition
        rows["quantity"] = "swap_following_" + rows.estimate.replace({"difference": "trained_minus_frozen"})
        rows["family"] = "replacement"
        rows["significant_fdr05"] = rows.p_fdr < 0.05
        return rows
    table = _clear(table.copy())
    if name in {"e6_macro", "e10_untaught"}:
        corrected = pd.read_csv(directory / "paired_auroc.csv").set_index(["family", "set", "model"])
        ix = (table.metric == "auroc") & (table.quantity == "trained_minus_frozen")
        if name == "e10_untaught":
            ix &= table.scope == "all"
            families = ["untaught"] * int(ix.sum())
        else:
            families = table.loc[ix, "set_kind"].replace({"main": "all"})
        keys = pd.MultiIndex.from_arrays([families, table.loc[ix, "set"], table.loc[ix, "backbone"]])
        table.loc[ix, "p_raw"] = corrected.loc[keys, "p_raw"].to_numpy()
        table.loc[ix, "p_fdr"] = corrected.loc[keys, "p_raw_adjusted"].to_numpy()
        table.loc[ix, "significant_fdr05"] = table.loc[ix, "p_fdr"] < 0.05
        table.loc[ix, "family"] = list(families)
    if name in REPORTED:
        family, rows = REPORTED[name]
        table = _adjust(table, rows(table), family)
    return table
