"""
analysis/paired_tests.py
Created on December 8, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from Inference.resume_utils import write_csv_if_changed
from .paired_statistics import centered_bootstrap_p, evaluation_groups, paired_auroc_samples


def _read_answers(path, ids):
    with path.open() as handle:
        rows = pd.DataFrame([json.loads(line) for line in handle if line.strip()]).set_index("qid")
    if not rows.index.is_unique or set(rows.index) != set(ids):
        raise ValueError(f"Question identifiers differ in {path.name}")
    return rows.loc[ids]


def _bootstrap_youden(labels, findings, groups, predictions):
    keys, group = np.unique(groups, return_inverse=True)
    units = np.unique(findings)
    rng = np.random.RandomState(0)
    counts = np.asarray([np.bincount(rng.randint(0, len(keys), len(keys)), minlength=len(keys)) for _ in range(1000)])
    point = np.zeros(2)
    boot = np.zeros((2, len(counts)))
    for finding in units:
        for label, sign in ((0, -1), (1, 1)):
            mask = (findings == finding) & (labels == label)
            denominator = counts @ np.bincount(group[mask], minlength=len(keys))
            for k, scores in enumerate(predictions):
                by_group = np.bincount(group[mask], weights=scores[mask], minlength=len(keys))
                with np.errstate(invalid="ignore", divide="ignore"):
                    boot[k] += sign * (counts @ by_group) / denominator / len(units)
                point[k] += sign * scores[mask].mean() / len(units)
    return point, boot


def _summary(point, replicates):
    v = replicates[np.isfinite(replicates)]
    return dict(point=point, mean=v.mean(), sd=v.std(ddof=1), lower=np.percentile(v, 2.5), upper=np.percentile(v, 97.5), n_valid=len(v))


def paired_tests(answers, question_sets, further_sets, findings_table, destination, models):
    info = pd.read_csv(findings_table, usecols=["set", "finding", "role"]).drop_duplicates()
    taught = set(info.loc[info.role == "taught", "finding"])
    main = set(info["set"].loc[~info["set"].str.startswith("ext_")])
    found = sorted(f.name for f in answers.iterdir() if f.is_dir() and "__" not in f.name and list(f.glob("eval__*.jsonl")))
    if set(found) != set(models):
        raise ValueError(f"The trained models of the configuration differ from the available answers: {set(models) ^ set(found)}")
    auc, replacement = [], []
    for path in sorted([*question_sets.glob("manifest_*.csv"), *further_sets.glob("manifest_*.csv")]):
        dataset = path.stem.removeprefix("manifest_")
        kind = "eval" if dataset in main else ("new_external" if path.parent == further_sets else "external")
        if dataset.startswith("bench") or dataset not in set(info["set"]):
            continue
        q = pd.read_csv(path, dtype={"group_id": str, "question_id": str}, low_memory=False).set_index("question_id").sort_index()
        groups = evaluation_groups(q)
        f, y = q.finding.to_numpy(), q.label.to_numpy()
        scopes = {"all": np.ones(len(y), dtype=bool), "untaught": ~np.isin(f, list(taught))} if kind == "eval" else {kind: np.ones(len(y), dtype=bool)}
        pools = None
        if kind == "eval":
            pools = pd.read_csv(question_sets / f"pools_{dataset}.csv", usecols=["case_id", "finding", "label", "group_id"], dtype={"case_id": str, "group_id": str}).drop_duplicates()
        for model in found:
            names = [model, *[f"{model}__main__seed{i}" for i in range(3)]]

            def prediction(task, name):
                return _read_answers(answers / name / f"{task}__{dataset}.jsonl", q.index)
            p = np.array([prediction(kind, name).p_yes.to_numpy(float) for name in names])
            samples = paired_auroc_samples(y, f, groups, p[0], p[1:])
            for family, z in scopes.items():
                if not z.any():
                    continue
                values = np.mean([samples[finding] for finding in np.unique(f[z])], axis=0)
                auc.append(dict(family=family, set=dataset, model=model, p_raw=centered_bootstrap_p(values[0], values[1:]), **_summary(values[0], values[1:])))
            if kind != "eval":
                continue
            for condition in ("same", "opp"):
                shown = y if condition == "same" else 1 - y
                donor_group = q[f"swap_{condition}_group_id"].astype(str)
                donor = (q.dataset + "|" + donor_group).to_numpy()
                if model == found[0]:
                    lookup = pd.DataFrame(dict(case_id=q[f"swap_{condition}_case_id"].astype(str), finding=f, expected=shown, expected_group=donor_group))
                    verified = lookup.merge(pools, on=["case_id", "finding"], how="left", validate="m:1")
                    if not ((verified.label == verified.expected) & (verified.group_id == verified.expected_group)).all() or (q.group_id == donor_group).any():
                        raise ValueError(f"Replacement reference or group mismatch in {dataset}/{condition}")
                pred = [prediction(f"swap_{condition}", name) for name in names]
                if not all(np.array_equal(a.label.to_numpy(), shown) for a in pred):
                    raise ValueError(f"Answer labels disagree with shown images in {dataset}/{condition}")
                votes = np.array([a.p_yes.to_numpy() >= 0.5 for a in pred])
                point, boot = _bootstrap_youden(shown, f, donor, [votes[0].astype(float), votes[1:].mean(axis=0)])
                for which, value, reps in (("frozen", point[0], boot[0]), ("trained", point[1], boot[1]), ("difference", point[1] - point[0], boot[1] - boot[0])):
                    replacement.append(dict(set=dataset, model=model, condition=condition, estimate=which,
                                            p_raw=centered_bootstrap_p(value, reps) if which == "difference" else np.nan, **_summary(value, reps)))
    if {row["set"] for row in auc} != set(info["set"]):
        raise ValueError(f"Missing question sets: {sorted(set(info['set']) - {row['set'] for row in auc})}")
    destination.mkdir(parents=True, exist_ok=True)
    a = pd.DataFrame(auc)
    a["p_raw_adjusted"] = a.groupby("family")["p_raw"].transform(false_discovery_control)
    write_csv_if_changed(a, str(destination / "paired_auroc.csv"))
    s = pd.DataFrame(replacement)
    diff = s.estimate == "difference"
    s.loc[diff, "p_adjusted"] = false_discovery_control(s.loc[diff, "p_raw"].to_numpy())
    write_csv_if_changed(s, str(destination / "replacement_by_shown_group.csv"))
