"""
analysis/image_replacement.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os

import numpy as np

from analysis.answer_stats import EvalSet, diff_row, joint_fdr, level_row, macro_rate, over_seeds, rate_weights, runs_of, answer_inputs, tables, write_table
from data_loader.sets import modality_sets
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path


PROJECT = "Selfground"
VERSION = 1


def swap_answers(es: EvalSet, label: str, task: str):
    a = es.answers(label, task)
    if a is None:
        return None
    a = a.reindex(es.q["question_id"])
    if a["p_yes"].isna().any():
        raise ValueError(f"{label} has questions of {es.set} without an answer under {task}")
    return (a["p_yes"].astype(float).to_numpy() >= 0.5).astype(float), a["label"].astype(int).to_numpy()


@single_shot_line("image_replacement", answer_inputs, version=VERSION)
def main_image_replacement(cfg_path: str) -> None:
    from config.serde import read_config
    from tqdm import tqdm
    cfg = read_config(cfg_path)[PROJECT]
    metric_rows, missing = [], []
    for set_name in tqdm(modality_sets(cfg), desc="[E7]", unit="set"):
        es = EvalSet(cfg, set_name, "main")
        fs = es.findings()
        for b in cfg["backbones"]:
            labels = {"frozen": [b], "trained": runs_of(cfg, b, "main")}
            ident = {"backbone": b, "set": set_name, "modality": es.modality}
            for task in ("swap_same", "swap_opp"):
                answers = {k: [swap_answers(es, x, task) for x in v] for k, v in labels.items()}
                if any(a is None for v in answers.values() for a in v):
                    missing.append(f"{b}/{set_name}/{task}")
                    continue
                shown = answers["frozen"][0][1]

                def masks(f, part, shown=shown):
                    return (es.q["finding"].to_numpy() == f) & (shown == part)
                sign = {1: 1.0, 0: -1.0}
                youden = {k: over_seeds([macro_rate(es, lambda f, y=y: y, masks, fs, sign) for y, _ in v]) for k, v in answers.items()}
                if any(v is None for v in youden.values()):
                    missing.append(f"{b}/{set_name}/{task}: a finding without both labels among its replacements")
                    continue
                for k in ("frozen", "trained"):
                    metric_rows.append({**ident, "condition": task, "quantity": f"swap_following_{k}", **level_row(youden[k], len(es.q), "difference",
                                                                                                                       f"{b}/{set_name}/{task}/{k}", strict=False)})
                d = answers["frozen"][0][0] - np.mean([y for y, _ in answers["trained"]], axis=0)
                metric_rows.append({**ident, "condition": task, "quantity": "swap_following_trained_minus_frozen", "family": "E7",
                                    **diff_row(youden["trained"], youden["frozen"], len(es.q), f"{b}/{set_name}/{task}/trained-frozen", strict=False),
                                    "p_raw": es.linear_perm_p(-d, rate_weights(es, masks, fs, sign))})
    joint_fdr(metric_rows)
    out = tables(cfg)
    write_table(metric_rows, os.path.join(out, "e7_swap_following.csv"), None)
    append_status(status_path(cfg, "image_replacement"), f"E7: {len(metric_rows)} swap rows")
    if missing:
        raise MissingInput(f"{len(missing)} (backbone, set, condition) parts lack their answers, first {missing[0]}; the tables cover the others")
