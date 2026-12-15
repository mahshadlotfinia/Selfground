"""
analysis/external_hospitals.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Dict

import numpy as np
import pandas as pd

from analysis.draw_stats import FusedArrays, draw_summary
from analysis.fused_answers import METRICS, draw_inputs, tables_dir
from data_loader.source_inputs import external_sets, read_answers
from heads.draws import evaluated, read_draws
from heads.kernel_logreg import answer_logit
from Inference.report_utils import metric_from_replicates
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path, write_csv_if_changed
from Inference.stats_utils import N_BOOT, BOOT_SEED, cluster_weights, weighted_auroc, weighted_sens_at_spec
from models.panel import panel


PROJECT = "Selfground"
VERSION = 1


def frozen_on_all(cfg: Dict, model: str, set_name: str, finding: str, key: str = "auc") -> Dict:
    dr = read_draws(cfg, set_name, finding)
    ans = read_answers(cfg, set_name, model, "original", dr["question_ids"].tolist())
    if not ans["p_yes"].notna().all():
        raise MissingInput(f"{model} {set_name}/{finding}: saved answers are missing")
    t, s = dr["labels"].astype(float), answer_logit(ans["p_yes"].to_numpy())
    w = cluster_weights(dr["groups"], N_BOOT, BOOT_SEED)
    boot = weighted_sens_at_spec(t, s, w, float(cfg["heads"]["specificity"])) if key == "sens" else weighted_auroc(t, s, w)
    return metric_from_replicates(boot, int(t.size), "proportion", f"{model}/{set_name}/{finding}/frozen/{key}", strict=key == "auc")


@single_shot_line("external_hospitals", draw_inputs, version=VERSION)
def main_external_hospitals(cfg_path: str) -> None:
    from config.serde import read_config
    from tqdm import tqdm
    cfg = read_config(cfg_path)[PROJECT]
    fa = FusedArrays(cfg)
    pair_n = int(cfg["e4"]["pair_budget"])
    rows, missing = [], []
    for model in tqdm([m["name"] for m in panel(cfg)], desc="[E4]", unit="model"):
        for set_name in external_sets(cfg):
            if fa.arrays(model, set_name) is None:
                missing.append(f"{model}/{set_name}")
                continue
            fs = sorted({k.split("__")[0] for k in fa.arrays(model, set_name)})
            for f, (key, metric) in ((f, m) for f in fs for m in METRICS):
                base = {"model": model, "set": set_name, "finding": f, "metric": metric}
                rows.append({**base, "variant": "frozen", "n_per_finding": 0, "quantity": "answer_all_questions", **frozen_on_all(cfg, model, set_name, f, key)})
                for n in [int(x) for x in cfg["draws"]["budgets"]]:
                    for method in ("head", "fused"):
                        v = fa.get(model, set_name, f, "source", f"{key}_{method}", n)
                        if v is not None:
                            rows.append({**base, "variant": "source hospital", "n_per_finding": n, "quantity": f"{method}_all_questions",
                                         **draw_summary(v, "proportion", f"{model}/{set_name}/{f}/source/{n}/{method}/{key}")})
                dr = read_draws(cfg, set_name, f)
                for n in [int(x) for x in cfg["draws"]["external_budgets"]]:
                    if not evaluated(dr, n):
                        continue
                    own = {m: fa.get(model, set_name, f, "own", f"{key}_{m}", n) for m in ("answer", "head", "fused")}
                    paired = fa.get(model, set_name, f, "source", f"paired_{key}_fused_{n}", pair_n)
                    quantities = {"external_answer": (own["answer"], "proportion"), "external_head": (own["head"], "proportion"),
                                  "external_fused": (own["fused"], "proportion"), "external_fused_minus_answer": (own["fused"] - own["answer"], "difference")}
                    if paired is not None:
                        quantities.update({"source_fused_same_questions": (paired, "proportion"),
                                           "source_fused_minus_external_fused": (paired - own["fused"], "difference"),
                                           "source_fused_minus_answer": (paired - own["answer"], "difference")})
                    for q, (v, unit) in quantities.items():
                        rows.append({**base, "variant": "external hospital", "n_per_finding": n, "source_budget": pair_n if q.startswith("source") else np.nan,
                                     "quantity": q, **draw_summary(v, unit, f"{model}/{set_name}/{f}/{n}/{q}/{key}")})
    write_csv_if_changed(pd.DataFrame(rows), os.path.join(tables_dir(cfg), "e4_external.csv"))
    append_status(status_path(cfg, "external_hospitals"), f"E4: {len(rows)} rows")
    if missing:
        raise MissingInput(f"{len(missing)} (model, external set) pairs have no fused answers, first {missing[0]}")
