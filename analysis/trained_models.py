"""
analysis/trained_models.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from analysis.answer_stats import (METRICS, EvalSet, Metric, diff_row, finding_blocks, joint_fdr, level_row, over_seeds, runs_of, answer_inputs,
                                   seed_of, size_pairs, tables, write_table)
from data_loader.sets import dev_dataset, modality_sets, role
from data_loader.source_inputs import external_sets, read_answers
from heads.kernel_logreg import answer_logit
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path
from Inference.stats_utils import pearson, spearman


PROJECT = "Selfground"
VERSION = 2


def question_features(cfg: Dict, backbone: str, es: EvalSet) -> np.ndarray:
    from features.extract import features_npz
    path = features_npz(cfg, backbone, es.set)
    if not os.path.exists(path):
        raise MissingInput(f"no image tokens of {backbone} on {es.set}; run main_image_tokens")
    with np.load(path, allow_pickle=False) as z:
        feats, row = z["features"], {str(c): i for i, c in enumerate(z["case_ids"])}
    absent = sorted(set(es.q["case_id"]) - set(row))
    if absent:
        raise MissingInput(f"{len(absent)} images of {es.set} have no image tokens of {backbone}, first {absent[0]}")
    return feats[[row[c] for c in es.q["case_id"]]]


def teacher_scores(cfg: Dict, backbone: str, seed: int, es: EvalSet, frozen: np.ndarray, feats: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    from training.teacher import read_teacher
    teacher = read_teacher(cfg, backbone, "main", "fused", seed)
    blocks, out = finding_blocks(cfg), {}
    for f in es.findings():
        if f not in blocks or f"{dev_dataset(blocks[f])}__{f}__w" not in teacher:
            continue
        key, idx = f"{dev_dataset(blocks[f])}__", es.rows(f)
        z = (feats[idx].astype(np.float64) - teacher[key + "mu"]) / teacher[key + "sd"]
        head = z @ teacher[f"{key}{f}__w"].astype(np.float64) + float(teacher[f"{key}{f}__b"])
        fused = head
        if f"{key}{f}__fuse_coef" in teacher:
            x = (np.column_stack([answer_logit(frozen[idx]), head]) - teacher[f"{key}{f}__fuse_mu"]) / teacher[f"{key}{f}__fuse_sd"]
            fused = x @ teacher[f"{key}{f}__fuse_coef"] + float(teacher[f"{key}{f}__fuse_intercept"])
        out[f] = (head, fused)
    return out


def _spread(es: EvalSet, per_finding: Dict[str, np.ndarray]) -> np.ndarray:
    s = np.full(len(es.q), np.nan)
    for f, v in per_finding.items():
        s[es.rows(f)] = v
    return s


def _models(cfg: Dict, backbone: str, es: EvalSet, missing: List[str]) -> Optional[Dict]:
    frozen = es.p(backbone)
    runs = runs_of(cfg, backbone, "main")
    trained = [es.p(r) for r in runs]
    if frozen is None or any(t is None for t in trained):
        return None
    out = {"frozen": [frozen], "trained": trained, "head": None, "fused": None, "taught": []}
    if es.kind != "new_external":
        try:
            feats = question_features(cfg, backbone, es)
            per_seed = [teacher_scores(cfg, backbone, seed_of(cfg, r), es, frozen, feats) for r in runs]
        except MissingInput as e:
            missing.append(f"{backbone}/{es.set} fused answer: {e}")
            return out
        taught = sorted(set.intersection(*[set(s) for s in per_seed]))
        out.update(head=[_spread(es, {f: s[f][0] for f in taught}) for s in per_seed], fused=[_spread(es, {f: s[f][1] for f in taught}) for s in per_seed],
                   taught=taught)
    return out


def _set_rows(cfg: Dict, es: EvalSet, b: str, m: Dict, finding_rows: List[Dict], macro_rows: List[Dict]) -> None:
    blocks, fs = finding_blocks(cfg), es.findings()
    ident = {"backbone": b, "set": es.set, "modality": es.modality, "set_kind": es.kind}
    for key, metric in METRICS.items():
        for f in fs:
            for method in ("frozen", "trained", "head", "fused"):
                if m[method] is not None and (method in ("frozen", "trained") or f in m["taught"]):
                    v = over_seeds([es.auroc(s, f, None, key) for s in m[method]])
                    finding_rows.append({**ident, "finding": f, "role": role(blocks[f]) if f in blocks else "not in the question sets", "method": method,
                                         "metric": metric, **level_row(v, int(len(es.rows(f))), "proportion", f"{b}/{es.set}/{f}/{method}/{key}", strict=False)})
        rule = key == "auroc"
        family = {"main": "E6", "external": "external_trained" if rule else "E6", "new_external": "E6"}[es.kind]
        fr, tr = _metric(es, m["frozen"], fs, key), _metric(es, m["trained"], fs, key)
        base = {**ident, "metric": metric, "n_findings": len(fs)}
        macro_rows += [{**base, "quantity": "frozen", **level_row(fr, len(es.q), "proportion", f"{b}/{es.set}/frozen/{key}", strict=rule)},
                       {**base, "quantity": "trained", **level_row(tr, len(es.q), "proportion", f"{b}/{es.set}/trained/{key}", strict=rule)},
                       {**base, "quantity": "trained_minus_frozen", "family": family, **diff_row(tr, fr, len(es.q), f"{b}/{es.set}/trained-frozen/{key}", strict=rule),
                        "p_raw": es.auroc_perm_p(m["trained"], m["frozen"], fs, None, key)}]
        if m["taught"]:
            tf, n_t = m["taught"], int(es.q["finding"].isin(m["taught"]).sum())
            q = {name: _metric(es, m[name], tf, key) for name in ("frozen", "trained", "head", "fused")}
            base = {**ident, "metric": metric, "n_findings": len(tf)}
            macro_rows += [{**base, "quantity": f"{name}_taught", **level_row(q[name], n_t, "proportion", f"{b}/{es.set}/{name} taught/{key}", strict=rule)}
                           for name in q]
            macro_rows.append({**base, "quantity": "trained_minus_fused_taught", "family": "trained_vs_fused" if es.kind == "main" and rule else "E6",
                               **diff_row(q["trained"], q["fused"], n_t, f"{b}/{es.set}/trained-fused/{key}", strict=rule),
                               "p_raw": es.auroc_perm_p(m["trained"], m["fused"], tf, None, key)})


def _metric(es: EvalSet, seeds, fs, key: str = "auroc") -> Optional[Metric]:
    return over_seeds([es.macro(s, fs, None, key) for s in seeds]) if seeds else None


def _largest_rows(cfg: Dict, es: EvalSet, trained_of: Dict[str, List[np.ndarray]], rows: List[Dict], missing: List[str]) -> None:
    blocks, fs, margin = finding_blocks(cfg), es.findings(), float(cfg["tests"]["margin"])
    scopes = {"all": fs, "taught": [f for f in fs if f in blocks and role(blocks[f]) == "taught"],
              "untaught": [f for f in fs if f in blocks and role(blocks[f]) == "untaught"]}
    for series, small, large in size_pairs(cfg):
        if small not in trained_of:
            continue
        try:
            saved = es.saved_p(large)
        except MissingInput as e:
            missing.append(f"{large}/{es.set}: {e}")
            continue
        ident = {"series": series, "smallest": small, "largest": large, "set": es.set, "modality": es.modality, "set_kind": es.kind}
        for (scope, sf), (key, metric) in ((sc, mt) for sc in scopes.items() if sc[1] for mt in METRICS.items()):
            rule, n = key == "auroc", int(es.q["finding"].isin(sf).sum())
            small_m, large_m = _metric(es, trained_of[small], sf, key), _metric(es, [saved], sf, key)
            base = {**ident, "scope": scope, "metric": metric, "n_findings": len(sf)}
            d = diff_row(small_m, large_m, n, f"{series}/{es.set}/{scope}/trained smallest-frozen largest/{key}", strict=rule)
            rows += [{**base, "quantity": "trained_smallest", **level_row(small_m, n, "proportion", f"{series}/{es.set}/{scope}/trained smallest/{key}", strict=rule)},
                     {**base, "quantity": "frozen_largest", **level_row(large_m, n, "proportion", f"{series}/{es.set}/{scope}/frozen largest/{key}", strict=rule)},
                     {**base, "quantity": "trained_smallest_minus_frozen_largest", "family": "E6", **d, "p_raw": es.auroc_perm_p(trained_of[small], [saved], sf, None, key),
                      "margin": margin, "within_margin": bool(d["mean_raw"] >= -margin)}]


@single_shot_line("trained_models", answer_inputs, version=VERSION)
def main_trained_models(cfg_path: str) -> None:
    from config.serde import read_config
    from tqdm import tqdm
    cfg = read_config(cfg_path)[PROJECT]
    sets = [(s, "main") for s in modality_sets(cfg)] + [(s, "external") for s in external_sets(cfg)] + [(s, "new_external") for s in cfg["new_externals"]["sets"]]
    finding_rows, macro_rows, largest_rows, stat_rows, missing = [], [], [], [], []
    for set_name, kind in tqdm(sets, desc="[E6]", unit="set"):
        try:
            es = EvalSet(cfg, set_name, kind)
        except MissingInput as e:
            missing.append(f"{set_name}: {e}")
            continue
        trained_of = {}
        for b in cfg["backbones"]:
            m = _models(cfg, b, es, missing)
            if m is None:
                missing.append(f"{b}/{set_name}")
                continue
            trained_of[b] = m["trained"]
            _set_rows(cfg, es, b, m, finding_rows, macro_rows)
            if kind != "new_external":
                stat_rows += _agreement(cfg, es, b, m["frozen"][0])
        if kind != "new_external":
            _largest_rows(cfg, es, trained_of, largest_rows, missing)
    joint_fdr(macro_rows, largest_rows)
    joint_fdr(stat_rows)
    out = tables(cfg)
    write_table(finding_rows, os.path.join(out, "e6_findings.csv"), None)
    write_table(macro_rows, os.path.join(out, "e6_macro.csv"), None)
    write_table(largest_rows, os.path.join(out, "e6_largest.csv"), None)
    write_table(stat_rows, os.path.join(out, "e6_saved_vs_in_process.csv"), None)
    append_status(status_path(cfg, "trained_models"), f"E6: {len(macro_rows)} macro rows")
    if missing:
        raise MissingInput(f"{len(missing)} (backbone, set) pairs lack their inputs, first {missing[0]}; the tables cover the others")


def _agreement(cfg: Dict, es: EvalSet, b: str, frozen: np.ndarray) -> List[Dict]:
    try:
        saved = read_answers(cfg, es.set, b, "original", es.q["question_id"].tolist())["p_yes"].to_numpy(dtype=float)
    except MissingInput:
        return []
    ident = {"backbone": b, "set": es.set, "modality": es.modality, "set_kind": es.kind}
    rows = []
    for measure, fn in (("spearman", spearman), ("pearson", pearson)):
        value, p, n = fn(saved, frozen)
        rows.append({**ident, "measure": f"{measure}_saved_vs_in_process_p_yes", "value": value, "family": "E6 agreement", "p_raw": p, "n_questions": n})
    return rows + [{**ident, "measure": "mean_absolute_difference_saved_vs_in_process_p_yes", "value": float(np.nanmean(np.abs(saved - frozen))),
                    "n_questions": int(np.isfinite(saved).sum())}]
