"""
analysis/referral_text.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import json
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from analysis.answer_stats import (METRICS, EvalSet, GroupedRows, binary_paired_test, diff_row, finding_blocks, joint_fdr, level_row, macro_rate,
                                   over_seeds, rate_weights, runs_of, answer_inputs, tables, write_table)
from data_loader.sets import modality_sets, role
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path


PROJECT = "Selfground"
VERSION = 2
TEXTS = (("none", "eval"), ("same", "referral_same"), ("other", "referral_other"))
COMPREHENSION_RULES = ("stems",)


def names_finding(text: str, terms: List[str]) -> bool:
    t = (text or "").lower()
    return any(re.search(r"\b" + re.escape(w), t) for w in terms)


def comprehension_stems(cfg: Dict) -> Dict[str, List[List[str]]]:
    from data_loader.sets import findings
    out = {str(f): [[str(x).lower() for x in g] for g in groups] for f, groups in cfg["answers"]["comprehension_stems"]}
    absent = sorted({f for _, f, _ in findings(cfg)} - set(out))
    if absent:
        raise ValueError(f"answers.comprehension_stems has no stems for {absent}")
    return out


def names_stems(answer: str, groups: Sequence[Sequence[str]]) -> bool:
    text = " ".join(str(answer or "").lower().split())
    return any(all(stem in text for stem in g) for g in groups)


def referral_p(es: EvalSet, labels: Sequence[str]) -> Optional[Dict[str, List[np.ndarray]]]:
    p = {t: [es.p(x, task) for x in labels] for t, task in TEXTS}
    return None if any(v is None for vs in p.values() for v in vs) else p


def yes_changes(p: Dict[str, List[np.ndarray]], t: str) -> List[np.ndarray]:
    return [(a >= 0.5).astype(float) - (n >= 0.5).astype(float) for a, n in zip(p[t], p["none"])]


def negative_masks(es: EvalSet):
    def masks(f, part):
        return (es.q["finding"].to_numpy() == f) & (es.y == part)
    return masks


def comprehension_hits(cfg: Dict, es: EvalSet, label: str, task: str, rule: str) -> Optional[np.ndarray]:
    a = es.answers(label, task)
    if a is None:
        return None
    a = a.reindex(es.q["question_id"])
    refs = [json.loads(r) for r in a["reference"]]
    stems = comprehension_stems(cfg)
    unnamed = sorted({r["named"] for r in refs if not names_stems(r["display"], stems[r["named"]])})
    if unnamed:
        raise ValueError(f"the stems of {unnamed} do not name their own display text")
    return np.array([names_stems(ans, stems[r["named"]]) for ans, r in zip(a["answer"], refs)], dtype=float)


def comprehension_none(cfg: Dict, es: EvalSet, label: str, task: str) -> Optional[np.ndarray]:
    a = es.answers(label, task)
    if a is None:
        return None
    stems, fs = comprehension_stems(cfg), es.findings()
    return np.array([not any(names_stems(ans, stems[f]) for f in fs) for ans in a.reindex(es.q["question_id"])["answer"]], dtype=float)


def _referral(cfg: Dict, es: EvalSet, b: str, rows: List[Dict], missing: List[str]) -> None:
    labels = {"frozen": [b], "trained": runs_of(cfg, b, "main")}
    p = {k: referral_p(es, xs) for k, xs in labels.items()}
    if any(v is None for v in p.values()):
        missing.append(f"{b}/{es.set}/referral")
        return
    fs, ident, masks = es.findings(), {"backbone": b, "set": es.set, "modality": es.modality}, negative_masks(es)
    change = {}
    for k in labels:
        for t, _ in TEXTS:
            for key, metric in METRICS.items():
                m = over_seeds([es.macro(x, fs, None, key) for x in p[k][t]])
                rows.append({**ident, "quantity": f"{key}_text_{t}_{k}", "metric": metric,
                             **level_row(m, len(es.q), "proportion", f"{b}/{es.set}/{key} {t} {k}", strict=key == "auroc")})
        for t in ("same", "other"):
            per_seed = yes_changes(p[k], t)
            m = over_seeds([macro_rate(es, lambda f, c=c: c, masks, fs, {0: 1.0}) for c in per_seed])
            if m is None:
                missing.append(f"{b}/{es.set}/referral: a finding without reference-negative questions")
                return
            change[(k, t)] = (m, np.mean(per_seed, axis=0))
            rows.append({**ident, "quantity": f"yes_share_change_negatives_text_{t}_{k}",
                         **level_row(change[(k, t)][0], int((es.y == 0).sum()), "difference", f"{b}/{es.set}/change {t} {k}", strict=False)})
    for t in ("same", "other"):
        (fr, cf), (tr, ct) = change[("frozen", t)], change[("trained", t)]
        rows.append({**ident, "quantity": f"frozen_minus_trained_change_text_{t}", "family": "referral_same" if t == "same" else "E8",
                     **diff_row(fr, tr, int((es.y == 0).sum()), f"{b}/{es.set}/referral change {t}", strict=False),
                     "p_raw": es.linear_perm_p(cf - ct, rate_weights(es, masks, fs, {0: 1.0}))})


def _comprehension(cfg: Dict, es: EvalSet, b: str, rows: List[Dict], missing: List[str]) -> None:
    labels = {"frozen": [b], "trained": runs_of(cfg, b, "main")}
    ident = {"backbone": b, "set": es.set, "modality": es.modality}
    everything = np.ones(len(es.q), dtype=bool)
    for task, rule in ((t, r) for t in ("comprehension_same", "comprehension_other") for r in COMPREHENSION_RULES):
        hits = {k: [comprehension_hits(cfg, es, x, task, rule) for x in xs] for k, xs in labels.items()}
        if any(h is None for v in hits.values() for h in v):
            missing.append(f"{b}/{es.set}/{task}")
            return
        m = {k: over_seeds([es.rate(h, everything) for h in v]) for k, v in hits.items()}
        base = {**ident, "rule": rule}
        rows += [{**base, "quantity": f"share_naming_{task}_{k}", **level_row(m[k], len(es.q), "proportion", f"{b}/{es.set}/{task}/{rule} {k}", strict=False)} for k in m]
        diff = {**base, "quantity": f"share_naming_{task}_trained_minus_frozen", **diff_row(m["trained"], m["frozen"], len(es.q), f"{b}/{es.set}/{task}/{rule} difference",
                                                                                         strict=False)}
        if rule == "stems":
            test = binary_paired_test(hits["trained"], hits["frozen"][0], everything, es.groups)
            diff.update(family="E8", test=test["test"], p_raw=test["p_raw"])
            none = {k: over_seeds([es.rate(comprehension_none(cfg, es, x, task), everything) for x in xs]) for k, xs in labels.items()}
            rows += [{**base, "quantity": f"share_naming_no_finding_{task}_{k}", **level_row(none[k], len(es.q), "proportion", f"{b}/{es.set}/{task}/none {k}", strict=False)}
                     for k in none]
        rows.append(diff)


def indication_pairs(cfg: Dict, label: str) -> Optional[pd.DataFrame]:
    from Inference.answers import read_model_answers
    try:
        a = read_model_answers(cfg, label, "indications", "mimic")
    except MissingInput:
        return None
    ref = a["reference"].map(json.loads)
    a = a.assign(kind=ref.map(lambda x: x["kind"]), indication=ref.map(lambda x: x["indication"]), group=ref.map(lambda x: x["group"]),
                 pair=a["qid"].str.rsplit("__", n=1).str[0], yes=(a["p_yes"].astype(float) >= 0.5).astype(float))
    wide = a.pivot(index="pair", columns="kind", values="yes")
    meta = a.drop_duplicates("pair").set_index("pair").loc[wide.index]
    terms = {f: list(t) for f, t in cfg["answers"]["indication_terms"]}
    return pd.DataFrame({"finding": meta["finding"].to_numpy(), "label": meta["label"].astype(int).to_numpy(), "group": meta["group"].astype(str).to_numpy(),
                         "named": [names_finding(t, terms[f]) for t, f in zip(meta["indication"], meta["finding"])],
                         "yes_none": wide["none"].to_numpy(), "yes_indication": wide["indication"].to_numpy()}, index=wide.index).sort_index()


def _indications(cfg: Dict, b: str, rows: List[Dict], missing: List[str]) -> None:
    labels = {"frozen": [b], "trained": runs_of(cfg, b, "main")}
    pairs = {k: [indication_pairs(cfg, x) for x in xs] for k, xs in labels.items()}
    if any(v is None for vs in pairs.values() for v in vs):
        missing.append(f"{b}/indications")
        return
    base = pairs["frozen"][0]
    if any(not v.index.equals(base.index) for vs in pairs.values() for v in vs):
        raise ValueError(f"the indication pairs of {b} and its trained runs differ")
    g = GroupedRows(base["group"].to_numpy())
    blocks = finding_blocks(cfg)
    taught = base["finding"].map(lambda f: f in blocks and role(blocks[f]) == "taught").to_numpy()
    for named, (lab, name), (scope, in_scope) in ((n, l, sc) for n in ("named",) for l in ((1, "positive"), (0, "negative"))
                                                  for sc in (("all", np.ones(len(base), dtype=bool)), ("taught", taught), ("untaught", ~taught))):
        mask = base[named].to_numpy() & (base["label"].to_numpy() == lab) & in_scope
        if mask.any():
            change = {k: [(v["yes_indication"] - v["yes_none"]).to_numpy() for v in vs] for k, vs in pairs.items()}
            m = {k: over_seeds([g.rate(c, mask) for c in v]) for k, v in change.items()}
            ident = {"backbone": b, "set": "mimic", "reference": name, "findings": scope}
            rows += [{**ident, "quantity": f"yes_share_change_indication_{k}", **level_row(m[k], int(mask.sum()), "difference", f"{b}/{named}/{name}/{scope}/{k}",
                                                                                            strict=False)} for k in m]
            diff = np.mean(change["trained"], axis=0) - change["frozen"][0]
            rows.append({**ident, "quantity": "yes_share_change_indication_trained_minus_frozen", "family": "E8",
                         **diff_row(m["trained"], m["frozen"], int(mask.sum()), f"{b}/{named}/{name}/{scope}/difference", strict=False),
                         "p_raw": g.linear_perm_p(diff, np.where(mask, 1.0 / mask.sum(), 0.0)), "n_patients": int(np.unique(base["group"][mask]).size)})


@single_shot_line("referral_text", answer_inputs, version=VERSION)
def main_referral_text(cfg_path: str) -> None:
    from config.serde import read_config
    from tqdm import tqdm
    cfg = read_config(cfg_path)[PROJECT]
    referral, comprehension, indications, missing = [], [], [], []
    for set_name in tqdm(modality_sets(cfg), desc="[E8]", unit="set"):
        es = EvalSet(cfg, set_name, "main")
        for b in cfg["backbones"]:
            _referral(cfg, es, b, referral, missing)
            _comprehension(cfg, es, b, comprehension, missing)
    for b in cfg["backbones"]:
        _indications(cfg, b, indications, missing)
    joint_fdr(referral, comprehension, indications)
    out = tables(cfg)
    write_table(referral, os.path.join(out, "e8_referral.csv"), None)
    write_table(comprehension, os.path.join(out, "e8_comprehension.csv"), None)
    write_table(indications, os.path.join(out, "e8_indications.csv"), None)
    append_status(status_path(cfg, "referral_text"), f"E8: {len(referral)} referral rows, {len(comprehension)} comprehension rows, {len(indications)} indication rows")
    if missing:
        raise MissingInput(f"{len(missing)} parts lack their answers, first {missing[0]}; the tables cover the others")
