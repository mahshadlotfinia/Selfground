"""
data_loader/sources/mammo.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import ast
from typing import Dict, Tuple

import pandas as pd

from data_loader.build_utils import file_signature, read_csv_defensively, tree_signature


DATASET = "vindr_mammo"


def source_signature(dcfg: Dict) -> Dict:
    return {"findings_csv": file_signature(dcfg["findings_csv"]), "breast_csv": file_signature(dcfg["breast_csv"]),
            "image_dir": tree_signature(dcfg["image_dir"])}


def finding_pools(fcfg: Dict, ev: pd.DataFrame, dcfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fa = read_csv_defensively(dcfg["findings_csv"], usecols=["image_id", "finding_categories"], dtype=str)
    cats = fa["finding_categories"].apply(ast.literal_eval)
    positive = set(fa.loc[cats.apply(lambda c: fcfg["source_label"] in c), "image_id"])
    annotated = set(fa.loc[cats.apply(lambda c: list(c) != [dcfg["no_finding_label"]]), "image_id"])
    birads = read_csv_defensively(dcfg["breast_csv"], usecols=["image_id", "breast_birads"], dtype=str).set_index("image_id")["breast_birads"]
    b = ev["key"].map(birads)
    if b.isna().any():
        raise ValueError(f"[{DATASET}] {int(b.isna().sum())} evaluation images have no breast BI-RADS")
    is_pos = ev["key"].isin(positive)
    is_neg = ~is_pos & (b.isin(dcfg["negative_birads"]) | (b.isin(dcfg["other_finding_birads"]) & ev["key"].isin(annotated)))
    return ev[is_pos].copy(), ev[is_neg].copy()
