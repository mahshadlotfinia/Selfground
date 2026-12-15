"""
analysis/fused_answers.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Dict, List

import pandas as pd

from analysis.draw_stats import FusedArrays, draw_summary, evaluated_findings, modality_findings
from heads.draws import draws_npz
from heads.fuse import fused_npz
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path, write_csv_if_changed
from models.panel import panel


PROJECT = "Selfground"
VERSION = 1
METRICS = (("auc", "auroc"), ("sens", "sensitivity_at_specificity_0.90"))


def tables_dir(cfg: Dict) -> str:
    return cfg["outputs"]["tables_dir"]


def draw_inputs(cfg: Dict) -> List[str]:
    sets = list(modality_findings(cfg))
    from data_loader.source_inputs import external_sets
    files = [fused_npz(cfg, m["name"], s) for m in panel(cfg) for s in sets + external_sets(cfg)]
    return files + [draws_npz(cfg, s, f) for s, fs in modality_findings(cfg).items() for f in fs]


@single_shot_line("fused_answers", draw_inputs, version=VERSION)
def main_fused_answers(cfg_path: str) -> None:
    from config.serde import read_config
    from tqdm import tqdm
    cfg = read_config(cfg_path)[PROJECT]
    fa, budgets = FusedArrays(cfg), [int(n) for n in cfg["draws"]["budgets"]]
    by_set = modality_findings(cfg)
    models = [m["name"] for m in panel(cfg)]
    finding_rows, missing = [], []
    for model in tqdm(models, desc="[E1]", unit="model"):
        for set_name, fs_all in by_set.items():
            if fa.arrays(model, set_name) is None:
                missing.append(f"{model}/{set_name}")
                continue
            for n in budgets:
                fs = evaluated_findings(cfg, set_name, fs_all, n)
                for f in fs:
                    for key, metric in METRICS:
                        for method in ("answer", "head", "fused"):
                            v = fa.get(model, set_name, f, "own", f"{key}_{method}", n)
                            finding_rows.append({"model": model, "set": set_name, "finding": f, "n_per_finding": n, "method": method, "metric": metric,
                                                 **draw_summary(v, "proportion", f"{model}/{set_name}/{f}/{n}/{method}/{metric}")})
    out = tables_dir(cfg)
    write_csv_if_changed(pd.DataFrame(finding_rows), os.path.join(out, "e1_findings.csv"))
    append_status(status_path(cfg, "fused_answers"), f"E1: {len(finding_rows)} finding rows")
    if missing:
        raise MissingInput(f"{len(missing)} (model, set) pairs have no fused answers, first {missing[0]}; the tables cover the others")
