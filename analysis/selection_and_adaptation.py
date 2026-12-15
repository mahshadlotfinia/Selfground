"""
analysis/selection_and_adaptation.py
Created on December 11, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.draw_intervals import fused_draws, summary
from analysis.original_probabilities import original_scores
from heads.draws import _stable, make_draws
from Inference.resume_utils import write_csv_if_changed
from Inference.stats_utils import weighted_auroc


SMALL_MODEL_PARAMETERS = 5.0e9
TIE_DECIMALS = 12


def selected(labeled, allowed):
    score = np.round(labeled.mean(axis=1), TIE_DECIMALS)
    score[~allowed] = -np.inf
    return score.argmax(axis=0)


def set_draws(question_sets, answers, fused, settings, budget, name, rows):
    q = pd.read_csv(Path(question_sets) / f"manifest_{name}.csv", dtype={"group_id": str, "question_id": str}).set_index("question_id").sort_index()
    models, findings = sorted(rows.model.unique()), sorted(rows.finding.unique())
    scores = {model: original_scores(Path(answers) / name / model / "original.jsonl", q.index) for model in models}
    shape = (len(models), len(findings), int(settings["n_draws"]))
    labeled, test, fitted = np.empty(shape), np.empty(shape), np.empty(shape)
    for j, finding in enumerate(findings):
        part = q[q.finding == finding]
        y = part.label.to_numpy()
        groups = pd.factorize(part.group_id, sort=True)[0]
        draws = make_draws(part, budget, settings, (int(settings["seed"]), _stable(name), _stable(finding), budget))["labeled"]
        inside = np.zeros((len(draws), len(part)), dtype=bool)
        inside[np.arange(len(draws))[:, None], draws] = True
        outside = np.stack([~np.isin(groups, groups[ix]) for ix in draws])
        for i, model in enumerate(models):
            raw = scores[model].loc[part.index].to_numpy(dtype=float)
            labeled[i, j] = weighted_auroc(y, raw, inside)
            test[i, j] = weighted_auroc(y, raw, outside)
            fitted[i, j] = fused_draws(str(fused), model, name)[f"{finding}__own__auc_fused_{budget}"]
    if not (np.isfinite(labeled).all() and np.isfinite(test).all() and np.isfinite(fitted).all()):
        raise ValueError(f"A draw of {name} has no AUROC at {budget} labeled images per finding")
    return models, labeled, test.mean(axis=1), fitted.mean(axis=1)


def selection_table(question_sets, answers, fused, folder, settings, parameters, budget):
    paired = Path(folder) / "paired"
    findings = pd.read_csv(paired / "original_finding_results.csv")
    findings = findings[findings.budget == budget]
    out = []
    for name, rows in findings.groupby("set"):
        models, labeled, zero_shot, fitted = set_draws(question_sets, answers, fused, settings, budget, name, rows)
        small = np.array([float(parameters[model]) <= SMALL_MODEL_PARAMETERS for model in models])
        draw = np.arange(zero_shot.shape[1])
        a, s = selected(labeled, np.ones(len(models), dtype=bool)), selected(labeled, small)
        quantities = {"small_minus_all": zero_shot[s, draw] - zero_shot[a, draw], "fused_small_minus_small": fitted[s, draw] - zero_shot[s, draw],
                      "fused_small_minus_all": fitted[s, draw] - zero_shot[a, draw]}
        out += [dict(set=name, quantity=k, budget=budget, models=len(models), small_models=int(small.sum()), **summary(v)) for k, v in quantities.items()]
    write_csv_if_changed(pd.DataFrame(out), str(paired / "selection_and_adaptation.csv"))
