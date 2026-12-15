"""
data_loader/sources/nct_crc.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Dict, Tuple

import pandas as pd

from data_loader.build_utils import tree_signature


DATASET = "nct_crc"


def source_signature(dcfg: Dict) -> Dict:
    return {"eval_dir": tree_signature(dcfg["eval_dir"]), "dev_dir": tree_signature(dcfg["dev_dir"])}


def finding_pools(fcfg: Dict, ev: pd.DataFrame, dcfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cls = ev["key"].str.split(os.sep).str[1]
    pos = cls == fcfg["source_label"]
    neg = ~pos & (cls != dcfg["background_class"])
    return ev[pos].copy(), ev[neg].copy()
