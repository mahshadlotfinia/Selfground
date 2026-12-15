"""
training/teacher.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data_loader.dev_sets import _skipping, read_sample
from data_loader.sets import dev_datasets, taught_on
from features.extract import features_npz
from heads.kernel_logreg import FitFailure, answer_logit, fit_kernel, fit_primal, group_folds, out_of_fold
from inference.answers import read_dev_answers
from Inference.resume_utils import MissingInput, append_status, read_build_params, run_build_unit, run_build_units, status_path, write_csv_atomic, write_npz_atomic
from training.runs import enumerate_runs, run_dir, setting_spec


PROJECT = "Selfground"
VERSION = 1
STAGE = "teachers"


def _stable(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "big")


def teacher_npz(cfg: Dict, backbone: str, variant: str, kind: str, seed: int) -> str:
    return os.path.join(cfg["outputs"]["teachers_dir"], backbone, f"{variant}__{kind}__seed{seed}.npz")


def items_csv(cfg: Dict, run_id: str) -> str:
    return os.path.join(run_dir(cfg, run_id), "items.csv")


def _features(cfg: Dict, backbone: str, dataset: str) -> Tuple[np.ndarray, Dict[str, int]]:
    path = features_npz(cfg, backbone, f"dev_{dataset}")
    if not os.path.exists(path):
        raise MissingInput(f"no image tokens of {backbone} on the development images of {dataset}; run main_backbone_inputs")
    with np.load(path, allow_pickle=False) as z:
        return z["features"].astype(np.float64), {str(c): i for i, c in enumerate(z["case_ids"])}


def fit_dataset(cfg: Dict, backbone: str, dataset: str, sample: pd.DataFrame, kind: str, seed: int) -> Tuple[Dict[str, np.ndarray], List[Dict]]:
    h = cfg["heads"]
    feats, row = _features(cfg, backbone, dataset)
    ans = read_dev_answers(cfg, backbone, dataset)
    arow = {str(c): i for i, c in enumerate(ans["case_ids"])}
    pool = sample[sample["role"] == "pool"]
    missing = [c for c in sample["case_id"] if c not in row or c not in arow]
    if missing:
        raise MissingInput(f"{backbone} {dataset}: {len(missing)} sample images lack image tokens or frozen answers, first {missing[0]}")
    Fp = feats[[row[c] for c in pool["case_id"]]]
    mu, sd = Fp.mean(axis=0), Fp.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    out = {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32), "pool_case_ids": pool["case_id"].to_numpy().astype(str)}
    notes = []
    for _, finding, _ in taught_on(cfg, dataset):
        lab = sample[(sample["role"] == "labeled") & (sample["finding"] == finding)]
        t = lab["label"].astype(int).to_numpy().astype(np.float64)
        note = {"dataset": dataset, "finding": finding, "n_labeled": int(t.size), "n_positive": int(t.sum()), "kind": kind}
        if t.size == 0 or min(int(t.sum()), int(t.size - t.sum())) < int(cfg["draws"]["min_per_class"]):
            notes.append({**note, "status": "no head: fewer than the minimum of images of one class"})
            continue
        if kind == "permuted":
            t = np.random.default_rng([int(seed), _stable(finding), _stable("permuted")]).permutation(t)
        Zl = (feats[[row[c] for c in lab["case_id"]]] - mu) / sd
        Zp = (Fp - mu) / sd
        j = list(ans["findings"]).index(finding)
        logit_l = answer_logit(ans["p_yes"][[arow[c] for c in lab["case_id"]], j])
        logit_p = answer_logit(ans["p_yes"][[arow[c] for c in pool["case_id"]], j])
        a, b = fit_kernel(Zl @ Zl.T, t, float(h["head_C"]))
        w = Zl.T @ a
        head_p = Zp @ w + b
        folds = group_folds(t, lab["group_id"].to_numpy(), int(seed), int(h["folds"]))
        fusion = None
        if kind != "head" and folds is not None:
            try:
                oof = out_of_fold(Zl @ Zl.T, t, folds, float(h["head_C"]), init=(a, b))
                X = np.column_stack([logit_l, oof])
                m2, s2 = X.mean(axis=0), np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
                coef, c0 = fit_primal((X - m2) / s2, t, float(h["fuse_C"]))
                fusion = (coef, c0, m2, s2)
            except FitFailure as e:
                note["fusion_failure"] = str(e)
        if kind == "head" or fusion is None:
            target = 1.0 / (1.0 + np.exp(-head_p))
            status = "head" if kind == "head" else "head only: the fusion could not be fit"
        else:
            coef, c0, m2, s2 = fusion
            target = 1.0 / (1.0 + np.exp(-(((np.column_stack([logit_p, head_p]) - m2) / s2) @ coef + c0)))
            status = kind
        out.update({f"{finding}__w": w.astype(np.float32), f"{finding}__b": np.array(b), f"{finding}__target": target.astype(np.float32)})
        if fusion is not None:
            out.update({f"{finding}__fuse_coef": fusion[0], f"{finding}__fuse_intercept": np.array(fusion[1]), f"{finding}__fuse_mu": fusion[2], f"{finding}__fuse_sd": fusion[3]})
        notes.append({**note, "status": status, "mean_target": float(target.mean())})
    return out, notes


def _teacher_params(cfg: Dict, backbone: str, variant: str, kind: str, seed: int) -> Dict:
    from data_loader.dev_sets import sample_csv
    from features.extract import _digest
    files = {}
    for d in dev_datasets(cfg):
        for path in (sample_csv(cfg, d, seed, variant), features_npz(cfg, backbone, f"dev_{d}"), os.path.join(cfg["outputs"]["answers_dir"], backbone, f"dev_{d}.npz")):
            files[os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path)] = _digest(read_build_params(path))
    return {"stage": STAGE, "version": VERSION, "backbone": backbone, "variant": variant, "kind": kind, "seed": int(seed), "heads": cfg["heads"], "inputs": files}


def _build_teacher(cfg: Dict, backbone: str, variant: str, kind: str, seed: int) -> None:
    arrays, notes = {}, []
    for d in dev_datasets(cfg):
        out, n = fit_dataset(cfg, backbone, d, read_sample(cfg, d, seed, variant), kind, seed)
        arrays.update({f"{d}__{k}": v for k, v in out.items()})
        notes += n
    path = teacher_npz(cfg, backbone, variant, kind, seed)
    write_npz_atomic(path, **arrays)
    write_csv_atomic(pd.DataFrame(notes), path[:-len(".npz")] + "_notes.csv")
    append_status(status_path(cfg, STAGE), f"{backbone} {variant} {kind} seed {seed}: {sum(1 for x in notes if x['status'] in ('fused', 'head', 'permuted'))} of {len(notes)} findings")


def read_teacher(cfg: Dict, backbone: str, variant: str, kind: str, seed: int) -> Dict[str, np.ndarray]:
    path = teacher_npz(cfg, backbone, variant, kind, seed)
    if read_build_params(path) is None:
        raise MissingInput(f"no teacher {backbone} {variant} {kind} seed {seed}; run main_teachers_sweep")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def build_items(cfg: Dict, run_id: str, backbone: str, setting: str, seed: int) -> pd.DataFrame:
    from data_loader.sets import findings as all_findings
    t, plan = cfg["training"], setting_spec(cfg, setting)
    rng = np.random.default_rng([int(seed), _stable(setting), _stable("items")])
    teacher = read_teacher(cfg, backbone, plan["variant"], plan["teacher"], seed) if plan["teacher"] != "none" else None
    by_modality: Dict[str, List[str]] = {}
    for m, f, _ in all_findings(cfg):
        by_modality.setdefault(m, []).append(f)
    rows, n_self = [], 0
    for d in dev_datasets(cfg):
        sample = read_sample(cfg, d, seed, plan["variant"])
        lab = sample[sample["role"] == "labeled"]
        pool = sample[sample["role"] == "pool"]
        for m, f, _ in taught_on(cfg, d):
            y = lab.loc[lab["finding"] == f, "label"].astype(int).to_numpy().astype(np.float64)
            if plan["teacher"] == "permuted" and y.size:
                y = np.random.default_rng([int(seed), _stable(f), _stable("permuted")]).permutation(y)
            labeled = [(c, f, float(v), m, d) for c, v in zip(lab.loc[lab["finding"] == f, "case_id"], y)]
            n_self += len(pool) + int(t["labeled_presentations"]) * len(labeled)
            if plan["items"] == "self":
                if teacher is not None and f"{d}__{f}__target" in teacher:
                    rows += [(c, f, float(v), m, d) for c, v in zip(teacher[f"{d}__pool_case_ids"], teacher[f"{d}__{f}__target"])]
                rows += labeled * int(t["labeled_presentations"])
            else:
                rows += labeled
    if plan["items"] == "labeled":
        base = rows
        rows = [base[i % len(base)] for i in range(n_self)] if base else []
    items = pd.DataFrame(rows, columns=["case_id", "finding", "target", "modality", "dataset"])
    n = len(items)
    shares = np.asarray(t["text_shares"], dtype=float)
    items["request"] = np.where(rng.random(n) < float(t["sentence_share"]), "sentence", "word")
    texts = rng.choice(["none", "same", "other"], size=n, p=shares / shares.sum()) if plan["text"] else np.array(["none"] * n)
    items["text"] = texts
    items["other_finding"] = [rng.choice([x for x in by_modality[m] if x != f]) if k == "other" else "" for m, f, k in zip(items["modality"], items["finding"], texts)]
    order = rng.permutation(n)
    items["describe"] = (order % int(t["keep_every"]) == 0) if plan["keep"] else False
    items.insert(0, "item", np.arange(n))
    return items


def main_teachers_sweep(cfg_path: str) -> None:
    from config.serde import read_config
    cfg = read_config(cfg_path)[PROJECT]
    runs = enumerate_runs(cfg)
    needed = sorted({(b, setting_spec(cfg, s)["variant"], setting_spec(cfg, s)["teacher"], k) for _, b, s, k in runs if setting_spec(cfg, s)["teacher"] != "none"})
    attempts = []
    for b, v, kind, k in needed:
        tag = f"{STAGE}_teacher__{b}__{v}__{kind}__seed{k}"

        def attempt(wait, b=b, v=v, kind=kind, k=k, tag=tag):
            path = teacher_npz(cfg, b, v, kind, k)
            return run_build_unit(cfg, tag, path, _teacher_params(cfg, b, v, kind, k), lambda: os.path.exists(path), lambda: _build_teacher(cfg, b, v, kind, k),
                                  wait=wait)
        attempts.append((tag, attempt))
    skipped: List[str] = []
    run_build_units([(tag, _skipping(a, tag, skipped)) for tag, a in attempts], f"[{STAGE}] teachers")
    item_attempts = []
    for rid, b, s, k in runs:
        tag = f"{STAGE}_items__{rid}"

        def attempt(wait, rid=rid, b=b, s=s, k=k, tag=tag):
            plan = setting_spec(cfg, s)
            params = {"stage": STAGE, "version": VERSION, "run": rid, "training": cfg["training"], "plan": plan,
                      "teacher": read_build_params(teacher_npz(cfg, b, plan["variant"], plan["teacher"], k)) if plan["teacher"] != "none" else None,
                      "samples": [read_build_params(os.path.join(cfg["outputs"]["dev_dir"], "samples", f"{d}__seed{k}__{plan['variant']}.csv")) for d in dev_datasets(cfg)]}
            path = items_csv(cfg, rid)
            return run_build_unit(cfg, tag, path, params, lambda: os.path.exists(path), lambda: write_csv_atomic(build_items(cfg, rid, b, s, k), path), wait=wait)
        item_attempts.append((tag, attempt))
    run_build_units([(tag, _skipping(a, tag, skipped)) for tag, a in item_attempts], f"[{STAGE}] item lists")
    if skipped:
        raise MissingInput(f"{len(skipped)} teacher or item unit(s) wait for their inputs, first: {skipped[0]}")
