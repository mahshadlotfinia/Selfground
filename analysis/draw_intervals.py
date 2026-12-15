"""
analysis/draw_intervals.py
Created on December 11, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.original_probabilities import original_scores
from heads.draws import _stable, make_draws
from Inference.resume_utils import write_csv_if_changed
from Inference.stats_utils import weighted_auroc


TOLERANCE = 2e-6


def summary(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), lower=float(np.percentile(v, 2.5)), upper=float(np.percentile(v, 97.5)),
                bound=float(np.percentile(v, 5)), draws=int(v.size))


@lru_cache(maxsize=None)
def fused_draws(fused, model, name):
    with np.load(Path(fused) / model / f"{name}.npz", allow_pickle=False) as z:
        return {k: z[k].astype(np.float64) for k in z.files if "__auc_fused_" in k}


def question_set_draws(question_sets, answers, fused, settings, budget, findings):
    out = {}
    for name, rows in findings.groupby("set"):
        q = pd.read_csv(Path(question_sets) / f"manifest_{name}.csv", dtype={"group_id": str, "question_id": str}).set_index("question_id").sort_index()
        tests = {}
        for finding in rows.finding.unique():
            part = q[q.finding == finding]
            groups = pd.factorize(part.group_id, sort=True)[0]
            labeled = make_draws(part, budget, settings, (int(settings["seed"]), _stable(name), _stable(finding), budget))["labeled"]
            tests[finding] = np.stack([~np.isin(groups, groups[ix]) for ix in labeled])
        for model, per_model in rows.groupby("model"):
            scores = original_scores(Path(answers) / name / model / "original.jsonl", q.index)
            arrays = fused_draws(str(fused), model, name)
            with_labels, without = [], []
            for row in per_model.itertuples():
                part = q[q.finding == row.finding]
                zero_shot = weighted_auroc(part.label.to_numpy(), scores.loc[part.index].to_numpy(dtype=float), tests[row.finding])
                fitted = arrays[f"{row.finding}__own__auc_fused_{budget}"]
                if abs(np.nanmean(fitted) - row.fused) > TOLERANCE or abs(np.nanmean(zero_shot) - row.raw) > TOLERANCE:
                    raise ValueError(f"The draws of {name}/{row.finding}/{model} do not reproduce the saved means")
                with_labels.append(fitted)
                without.append(zero_shot)
            out[(name, model)] = (np.mean(with_labels, axis=0), np.mean(without, axis=0), len(with_labels))
    return out


def draw_interval_tables(question_sets, answers, fused, folder, settings, series, budget):
    paired = Path(folder) / "paired"
    findings = pd.read_csv(paired / "original_finding_results.csv")
    draws = question_set_draws(question_sets, answers, fused, settings, budget, findings[findings.budget == budget])
    pairs = [dict(model=model, set=name, budget=budget, findings=count, **summary(fitted - zero_shot)) for (name, model), (fitted, zero_shot, count) in draws.items()]
    write_csv_if_changed(pd.DataFrame(pairs), str(paired / "draw_interval_pairs.csv"))
    names = sorted({name for name, _ in draws})
    sizes = [dict(small=small, large=large, set=name, budget=budget, **summary(draws[(name, small)][0] - draws[(name, large)][1])) for small, large in series for name in names]
    write_csv_if_changed(pd.DataFrame(sizes), str(paired / "draw_interval_sizes.csv"))
    external = pd.read_csv(paired / "native_external_comparisons.csv")
    rows = []
    for (model, modality), part in external.groupby(["model", "modality"]):
        per_draw = []
        for row in part.itertuples():
            moved = fused_draws(str(fused), model, row.set)[f"{row.finding}__source__auc_fused_{budget}"]
            if abs(np.nanmean(moved) - row.fused_all_questions) > TOLERANCE:
                raise ValueError(f"The draws of {row.set}/{row.finding}/{model} do not reproduce the saved mean")
            per_draw.append(moved - row.raw)
        rows.append(dict(model=model, modality=modality, rows=len(part), **summary(np.mean(per_draw, axis=0))))
    write_csv_if_changed(pd.DataFrame(rows), str(paired / "draw_interval_external.csv"))
