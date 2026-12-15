"""
analysis/settings_and_readers.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from analysis.answer_stats import METRICS, EvalSet, GroupedRows, binary_paired_test, diff_row, joint_fdr, level_row, over_seeds, runs_of, answer_inputs, tables, write_table
from data_loader.sets import modality_sets
from data_loader.source_inputs import external_sets
from Inference.report_utils import metric_row
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path


PROJECT = "Selfground"
VERSION = 2


def _settings(cfg: Dict, rows: List[Dict], missing: List[str]) -> None:
    b = str(cfg["dev"]["e11_backbone"])
    sets = [(s, "main") for s in modality_sets(cfg)] + [(s, "external") for s in external_sets(cfg)]
    for set_name, kind in sets:
        es = EvalSet(cfg, set_name, kind)
        fs = es.findings()
        main_p = [es.p(r) for r in runs_of(cfg, b, "main")]
        if any(x is None for x in main_p):
            missing.append(f"{b}/{set_name}/main")
            continue
        ident = {"backbone": b, "set": set_name, "modality": es.modality, "set_kind": kind}
        for setting, _, _ in cfg["training"]["e11"]:
            s_p = [es.p(r) for r in runs_of(cfg, b, setting)]
            if any(x is None for x in s_p):
                missing.append(f"{b}/{set_name}/{setting}")
                continue
            for key, metric in METRICS.items():
                main = over_seeds([es.macro(x, fs, None, key) for x in main_p])
                other = over_seeds([es.macro(x, fs, None, key) for x in s_p])
                base = {**ident, "setting": setting, "metric": metric}
                rows += [{**base, "quantity": "level", **level_row(other, len(es.q), "proportion", f"{set_name}/{setting}/{key}", strict=key == "auroc")},
                         {**base, "quantity": "setting_minus_main", "family": "E11", **diff_row(other, main, len(es.q), f"{set_name}/{setting}-main/{key}",
                                                                                                 strict=key == "auroc"),
                          "p_raw": es.auroc_perm_p(s_p, main_p, fs, None, key)}]


def reader_answers(cfg: Dict, label: str) -> Optional[pd.DataFrame]:
    from Inference.answers import read_model_answers
    try:
        return read_model_answers(cfg, label, "readers", "reader_set").set_index("qid").sort_index()
    except MissingInput:
        return None


def reader_kept(cfg: Dict) -> pd.Index:
    cases = pd.read_csv(cfg["inputs"]["reader_cases_csv"], low_memory=False, keep_default_na=False, dtype=str)
    return pd.Index(cases.loc[~cases["label_source"].isin([str(x) for x in cfg["answers"]["reader_left_out"]]), "case_id"])


def reader_correct(base: pd.DataFrame, a: pd.DataFrame) -> np.ndarray:
    y = base["label"].astype(int).to_numpy()
    return ((a.loc[base.index, "p_yes"].astype(float).to_numpy() >= 0.5) == (y == 1)).astype(float)


def reader_groups(base: pd.DataFrame) -> GroupedRows:
    return GroupedRows(base["reference"].map(lambda r: json.loads(r)["group"]).to_numpy())


def _readers(cfg: Dict, rows: List[Dict], missing: List[str]) -> None:
    kept = reader_kept(cfg)
    for b in cfg["backbones"]:
        labels = {"frozen": [b], "trained": runs_of(cfg, b, "main")}
        answers = {k: [reader_answers(cfg, x) for x in xs] for k, xs in labels.items()}
        if any(a is None for v in answers.values() for a in v):
            missing.append(f"{b}/readers")
            continue
        base = answers["frozen"][0]
        base = base.loc[base.index.isin(kept)]
        g, everything = reader_groups(base), np.ones(len(base), dtype=bool)
        correct = {k: [reader_correct(base, v) for v in vs] for k, vs in answers.items()}
        m = {k: over_seeds([g.rate(c, everything) for c in v]) for k, v in correct.items()}
        ident = {"backbone": b, "set": "reader_set"}
        rows += [{**ident, "quantity": f"accuracy_{k}", **level_row(m[k], len(base), "proportion", f"{b}/readers/{k}")} for k in m]
        test = binary_paired_test(correct["trained"], correct["frozen"][0], everything, g.groups)
        rows.append({**ident, "quantity": "accuracy_trained_minus_frozen", "family": "E11", "test": test["test"], "p_raw": test["p_raw"],
                     **diff_row(m["trained"], m["frozen"], len(base), f"{b}/readers/difference")})


@single_shot_line("settings_and_readers", answer_inputs, version=VERSION)
def main_settings_and_readers(cfg_path: str) -> None:
    from config.serde import read_config
    cfg = read_config(cfg_path)[PROJECT]
    settings, readers, missing = [], [], []
    _settings(cfg, settings, missing)
    _readers(cfg, readers, missing)
    n = len(reader_kept(cfg))
    readers += [{"backbone": f"radiologist {name}", "set": "reader_set", "quantity": "accuracy_radiologist",
                 **metric_row(float(acc), np.nan, np.nan, np.nan, n, "proportion", f"radiologist {name}")} for name, acc in cfg["answers"]["reader_accuracy"]]
    joint_fdr(settings, readers)
    out = tables(cfg)
    write_table(settings, os.path.join(out, "e11_settings.csv"), None)
    write_table(readers, os.path.join(out, "e11_readers.csv"), None)
    append_status(status_path(cfg, "settings_and_readers"), f"E11: {len(settings)} setting rows, {len(readers)} reader rows")
    if missing:
        raise MissingInput(f"{len(missing)} parts lack their answers, first {missing[0]}; the tables cover the others")
