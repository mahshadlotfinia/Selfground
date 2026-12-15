"""
analysis/original_probabilities.py
Created on December 8, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from heads.draws import _stable, make_draws
from heads.kernel_logreg import answer_logit, group_folds
from Inference.resume_utils import write_csv_if_changed
from Inference.stats_utils import weighted_auroc, weighted_sens_at_spec


def paired_draws(part, budget, draw_settings, name, finding, missing, folds):
    draw_seed = (int(draw_settings["seed"]), _stable(name), _stable(finding), budget)
    draws = make_draws(part, budget, draw_settings, draw_seed)
    groups = pd.factorize(part.group_id, sort=True)[0]
    labeled = draws["labeled"]
    if not len(labeled):
        raise ValueError(f"No label draws for {name}/{finding} at {budget} labels")
    test = np.stack([~np.isin(groups, groups[ix]) for ix in labeled])
    if not np.array_equal(test.sum(axis=1), draws["n_test"]):
        raise ValueError(f"Draw membership mismatch in {name}/{finding}")
    valid = np.ones(len(labeled), dtype=bool)
    if missing:
        y = part.label.to_numpy()
        valid = np.array([group_folds(y[ix], groups[ix], number, folds) is not None for number, ix in enumerate(labeled)])
        if (~valid).sum() != missing:
            raise ValueError(f"Group folds disagree with the saved fits in {name}/{finding}")
    return test, valid


def original_scores(path, index):
    with path.open() as handle:
        answers = pd.DataFrame([json.loads(line) for line in handle if line.strip()])
    if "repeat" in answers:
        answers = answers[answers["repeat"].fillna(0) == 0]
    values = answers.set_index("question_id", verify_integrity=True).reindex(index).p_yes
    if not values.between(0, 1).all():
        raise ValueError(f"Incomplete or invalid probabilities in {path.name}")
    return values


def budget_rows(question_sets, panel_answers, finding_table, draw_settings, budget, main_budget, folds):
    results = pd.read_csv(finding_table, low_memory=False)
    sens = results[(results.metric == "sensitivity_at_specificity_0.90") & (results.n_per_finding == budget) & (results.method == "fused")].set_index(["set", "finding", "model"])
    results = results[(results.metric == "auroc") & (results.n_per_finding == budget)]
    levels = results.pivot(index=["set", "finding", "model"], columns="method", values="mean_raw")
    failed = results[results.method == "fused"].groupby(["set", "finding"]).n_draws_undefined
    if not (failed.nunique() == 1).all():
        raise ValueError("The number of draws without a fused answer differs across models")
    rows = []
    for name in levels.index.get_level_values("set").unique():
        q = pd.read_csv(Path(question_sets) / f"manifest_{name}.csv", dtype={"group_id": str, "question_id": str}).set_index("question_id").sort_index()
        scores = {model: original_scores(Path(panel_answers) / name / model / "original.jsonl", q.index) for model in levels.loc[name].index.get_level_values("model").unique()}
        for finding in levels.loc[name].index.get_level_values("finding").unique():
            part = q[q.finding == finding]
            test, fitted = paired_draws(part, budget, draw_settings, name, finding, int(failed.first().loc[(name, finding)]), folds)
            y = part.label.to_numpy()
            for model, saved in levels.loc[(name, finding)].iterrows():
                raw = scores[model].loc[part.index].to_numpy(dtype=float)
                clipped = weighted_auroc(y, answer_logit(raw), test)
                original = weighted_auroc(y, raw, test)
                valid = np.isfinite(clipped) & np.isfinite(original)
                if not valid.any() or not np.isfinite([saved.answer, saved.fused]).all():
                    raise ValueError(f"No paired AUROC for {name}/{finding}/{model}")
                if abs(clipped[valid].mean() - saved.answer) > 2e-5:
                    raise ValueError(f"The saved zero-shot AUROC of {name}/{finding}/{model} is not reproduced: {clipped[valid].mean()}, {saved.answer}")
                row = dict(set=name, finding=finding, model=model, budget=budget, questions=len(part), raw=original[valid & fitted].mean(), head=saved["head"], fused=saved.fused)
                if budget == main_budget:
                    row["raw_sensitivity"] = weighted_sens_at_spec(y, raw, test, .90)[valid & fitted].mean()
                    row["fused_sensitivity"] = sens.loc[(name, finding, model), "mean_raw"]
                rows.append(row)
    return pd.DataFrame(rows)


def question_sets_table(question_sets, answers, folder, settings, series, main_budget, margin, folds):
    paired = folder / "paired"
    findings = pd.concat([budget_rows(question_sets, answers, folder / "e1_findings.csv", settings, budget, main_budget, folds) for budget in settings["budgets"]], ignore_index=True)
    write_csv_if_changed(findings, str(paired / "original_finding_results.csv"))
    sizes, totals = [], []
    for n, part in findings.groupby("budget"):
        cells = part.groupby(["model", "set"])[["fused", "head", "raw"]].mean()
        delta = cells.fused - cells.raw
        comparisons = []
        for small, large in series:
            comp = cells.loc[small].subtract(cells.loc[large, "raw"], axis="index").rename(columns={"fused": "with_fusion", "head": "with_head", "raw": "without"})
            comparisons.append(comp.reset_index().assign(n=n, model=small, large=large))
        c = pd.concat(comparisons, ignore_index=True)
        sizes.append(c)
        totals.append(dict(n=n, findings=part.finding.nunique(), pairs=len(delta), gains=(delta > 0).sum(), median=delta.median(), matched=(c.with_fusion >= -margin).sum(),
                           head_matched=(c.with_head >= -margin).sum(), baseline=(c.without >= -margin).sum()))
    write_csv_if_changed(pd.concat(sizes, ignore_index=True), str(paired / "native_size_cells.csv"))
    write_csv_if_changed(pd.DataFrame(totals), str(paired / "native_budget_summary.csv"))
    return findings[findings.budget == main_budget].set_index(["model", "finding"])


def external_sets_table(question_sets, answers, folder, settings, internal, main_budget, folds):
    table = pd.read_csv(folder / "e4_external.csv", low_memory=False).query("metric == 'auroc'")
    keys = ["set", "finding", "model"]
    moved = table.query("variant == 'source hospital' and n_per_finding == @main_budget").pivot(index=keys, columns="quantity", values="mean_raw")
    local = table.query("variant == 'external hospital'").pivot(index=keys + ["n_per_finding"], columns="quantity", values="mean_raw")
    failures = table.query("variant == 'external hospital' and quantity == 'external_fused'").set_index(keys + ["n_per_finding"]).n_draws_undefined
    difference_failures = table.query("variant == 'external hospital' and quantity == 'source_fused_minus_external_fused'").set_index(keys + ["n_per_finding"]).n_draws_undefined
    modalities = pd.read_csv(folder / "e6_macro.csv", usecols=["set", "modality"]).drop_duplicates().set_index("set").modality
    fixed_rows, local_rows = [], []
    for name in moved.index.get_level_values("set").unique():
        manifest = pd.read_csv(question_sets / f"manifest_{name}.csv", dtype={"question_id": str, "group_id": str}).set_index("question_id").sort_index()
        masks = {}
        for model in moved.loc[name].index.get_level_values("model").unique():
            scores = original_scores(answers / name / model / "original.jsonl", manifest.index)
            for finding, part in manifest.groupby("finding"):
                key = (name, finding, model)
                if key not in moved.index:
                    continue
                y, probability = part.label.to_numpy(), scores.loc[part.index].to_numpy()
                raw = weighted_auroc(y, probability, np.ones((1, len(part))))[0]
                fitted = moved.loc[key]
                src = internal.loc[(model, finding)]
                fixed_rows.append(dict(set=name, modality=modalities.loc[name], finding=finding, model=model, raw=raw, fused_all_questions=fitted.fused_all_questions,
                                       head_all_questions=fitted.head_all_questions, external_gain=fitted.fused_all_questions - raw, main_gain=src.fused - src.raw))
                for n in settings["external_budgets"]:
                    index = (*key, n)
                    if index not in local.index or not np.isfinite(local.loc[index].source_fused_same_questions):
                        continue
                    missing = int(failures.loc[index])
                    mask_key = (finding, n, missing)
                    if mask_key not in masks:
                        masks[mask_key] = paired_draws(part, n, settings, name, finding, missing, folds)
                    test, valid = masks[mask_key]
                    row = local.loc[index]
                    if difference_failures.loc[index] != missing or not np.isfinite(row.source_fused_minus_external_fused):
                        raise ValueError(f"The draws of the two fused answers differ in {name}/{finding}/{n}/{model}")
                    local_rows.append(dict(set=name, finding=finding, labels=n, model=model, raw=weighted_auroc(y, probability, test)[valid].mean(), local=row.external_fused,
                                           transferred=row.external_fused + row.source_fused_minus_external_fused, valid=int(valid.sum())))
    write_csv_if_changed(pd.DataFrame(fixed_rows), str(folder / "paired" / "native_external_comparisons.csv"))
    write_csv_if_changed(pd.DataFrame(local_rows), str(folder / "paired" / "native_external_labels.csv"))
