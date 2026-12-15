"""
data_loader/sources/cxr.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

from typing import Dict, Tuple

import pandas as pd

from data_loader.build_utils import file_signature, read_csv_defensively, tree_signature


DATASET = "vindr_cxr"


def source_signature(dcfg: Dict) -> Dict:
    return {"labels_csv": file_signature(dcfg["labels_csv"]), "boxes_csv": file_signature(dcfg["boxes_csv"]),
            "dicom_meta_csvs": [file_signature(p) for p in dcfg["dicom_meta_csvs"]], "image_dir": tree_signature(dcfg["image_dir"])}


def finding_pools(fcfg: Dict, ev: pd.DataFrame, dcfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    col = fcfg["source_label"]
    lab = read_csv_defensively(dcfg["labels_csv"], usecols=["image_id", col], dtype={"image_id": str})
    values = lab.set_index("image_id")[col]
    odd = set(values.dropna().unique()) - {0, 1}
    if odd:
        raise ValueError(f"[{DATASET}] column {col} holds values other than 0 and 1: {sorted(odd)}")
    label = ev["key"].map(values)
    if label.isna().any():
        raise ValueError(f"[{DATASET}] {int(label.isna().sum())} evaluation images have no value for {col}")
    return ev[label == 1].copy(), ev[label == 0].copy()


def dev_finding_pools(fcfg: Dict, dev: pd.DataFrame, dcfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pos, neg = finding_pools(fcfg, dev, dcfg)
    ann = read_csv_defensively(dcfg["boxes_csv"], usecols=["image_id", "class_name"], dtype={"image_id": str})
    drawn = set(ann.loc[ann["class_name"] == fcfg["source_label"], "image_id"])
    return pos, neg[~neg["key"].isin(drawn)].copy()
