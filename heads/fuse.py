"""
heads/fuse.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_loader.sets import findings
from data_loader.source_inputs import external_sets, read_answers, read_manifest, run_jsonl
from features.extract import features_npz
from heads.draws import draws_npz, evaluated, read_draws
from heads.kernel_logreg import FitFailure, answer_logit, fit_kernel, group_folds, head_and_fused, nested_fused, sens_at_spec
from Inference.resume_utils import (MissingInput, append_status, digest_file, read_build_params, run_build_unit, run_build_units, status_path, write_csv_atomic,
                                    write_npz_atomic)
from Inference.stats_utils import auroc_batch


PROJECT = "Selfground"
VERSION = 2
SOURCE_VERSION = 3
UNIT_VERSION = 3
STAGE = "fused"
METHODS = ("answer", "head", "fused")


def fused_dir(cfg: Dict, model: str) -> str:
    return os.path.join(cfg["outputs"]["fused_dir"], model)


def fused_npz(cfg: Dict, model: str, set_name: str) -> str:
    return os.path.join(fused_dir(cfg, model), f"{set_name}.npz")


def _digest(obj) -> str:
    return hashlib.blake2b(json.dumps(obj, sort_keys=True, default=str).encode("utf-8"), digest_size=16).hexdigest()


_IDENTITIES: Dict[Tuple[str, int, int], str] = {}


def features_identity(cfg: Dict, model: str, set_name: str) -> str:
    from features.extract import member_shape
    path = features_npz(cfg, model, set_name)
    if not os.path.exists(path):
        raise MissingInput(f"no image tokens of {model} on {set_name}; run main_image_tokens")
    st = os.stat(path)
    key = (path, int(st.st_size), int(st.st_mtime_ns))
    if key not in _IDENTITIES:
        with np.load(path, allow_pickle=False) as z:
            bp = {k: str(z[k]) for k in z.files if k.startswith("_bp_")}
        _IDENTITIES[key] = _digest(bp | {"shape": list(member_shape(path, "features") or [])})
    return _IDENTITIES[key]


def standardized_features(cfg: Dict, model: str, set_name: str) -> Tuple[np.ndarray, Dict[str, int]]:
    path = features_npz(cfg, model, set_name)
    if not os.path.exists(path):
        raise MissingInput(f"no image tokens of {model} on {set_name}; run main_image_tokens")
    with np.load(path, allow_pickle=False) as z:
        feats, ids = z["features"].astype(np.float64), [str(x) for x in z["case_ids"]]
    sd = feats.std(axis=0)
    z = ((feats - feats.mean(axis=0)) / np.where(sd > 0, sd, 1.0)).astype(np.float32)
    return z, {c: i for i, c in enumerate(ids)}


def finding_inputs(cfg: Dict, model: str, set_name: str, finding: str, feats: Tuple[np.ndarray, Dict[str, int]]) -> Dict:
    draws = read_draws(cfg, set_name, finding)
    z, row = feats
    missing = [c for c in draws["case_ids"] if c not in row]
    if missing:
        raise MissingInput(f"{model} {set_name}: {len(missing)} question images have no image tokens, first {missing[0]}")
    ans = read_answers(cfg, set_name, model, "original", draws["question_ids"].tolist())
    if not ans["p_yes"].notna().all():
        raise MissingInput(f"{model} {set_name}/{finding}: {int(ans['p_yes'].isna().sum())} questions have no saved P(Yes)")
    return {"draws": draws, "Z": z[[row[c] for c in draws["case_ids"]]], "t": draws["labels"].astype(np.float64),
            "logit": answer_logit(ans["p_yes"].to_numpy()), "gc": pd.factorize(pd.Series(draws["groups"]), sort=True)[0]}


def draw_scores(K: np.ndarray, t: np.ndarray, logit: np.ndarray, gc: np.ndarray, lab: np.ndarray, settings: Dict, seed: int,
                nested: bool) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    test = np.flatnonzero(~np.isin(gc, gc[lab]))
    hc, fc = float(settings["head_C"]), float(settings["fuse_C"])
    folds = group_folds(t[lab], gc[lab], seed, int(settings["folds"]))
    K_ll, K_tl = K[np.ix_(lab, lab)], K[np.ix_(test, lab)]
    if folds is None:
        a, b = fit_kernel(K_ll, t[lab], hc)
        return test, K_tl @ a + b, None, None
    head, fused = head_and_fused(K_ll, K_tl, t[lab], logit[lab], logit[test], folds, hc, fc)
    oof = nested_fused(K_ll, t[lab], logit[lab], gc[lab], folds, hc, fc, seed) if nested and fused is not None else None
    return test, head, fused, oof


def _metrics(t: np.ndarray, scores: Dict[str, np.ndarray], valid: Dict[str, np.ndarray], spec: float) -> Dict[str, np.ndarray]:
    out = {}
    tt = np.broadcast_to(t, valid["answer"].shape)
    for m, s in scores.items():
        v = valid[m]
        out[f"auc_{m}"] = auroc_batch(tt, np.where(v, s, 0.0), v).astype(np.float32)
        out[f"sens_{m}"] = np.array([sens_at_spec(t[v[d]], s[d, v[d]], spec) if v[d].any() else np.nan for d in range(v.shape[0])], dtype=np.float32)
    return out


def budget_metrics(K: np.ndarray, t: np.ndarray, logit: np.ndarray, gc: np.ndarray, L: np.ndarray, settings: Dict, nested: bool) -> Dict[str, np.ndarray]:
    nd, N = L.shape[0], t.size
    scores = {m: np.zeros((nd, N)) for m in METHODS}
    valid = {m: np.zeros((nd, N), dtype=bool) for m in METHODS}
    lab_answer, lab_fused = np.full(nd, np.nan, dtype=np.float32), np.full(nd, np.nan, dtype=np.float32)
    for d in range(nd):
        lab = L[d]
        test, head, fused, oof = draw_scores(K, t, logit, gc, lab, settings, d, nested)
        for m, s in (("answer", logit[test]), ("head", head), ("fused", fused)):
            if s is not None:
                scores[m][d, test], valid[m][d, test] = s, True
        lab_answer[d] = auroc_batch(t[lab], logit[lab])[0]
        if oof is not None:
            lab_fused[d] = auroc_batch(t[lab], oof)[0]
    out = _metrics(t, scores, valid, float(settings["specificity"]))
    out.update(auc_lab_answer=lab_answer, auc_lab_fused=lab_fused, n_test=valid["answer"].sum(axis=1).astype(np.int32),
               n_no_fusion=np.array(int((~valid["fused"].any(axis=1)).sum())))
    return out


def source_metrics(K_ss: np.ndarray, K_es: np.ndarray, src: Dict, ext: Dict, L_src: np.ndarray, ext_draws: Dict, pair_budget: int, settings: Dict) -> Dict:
    nd, N = L_src.shape[0], ext["t"].size
    hc, fc = float(settings["head_C"]), float(settings["fuse_C"])
    scores = {m: np.zeros((nd, N)) for m in ("head", "fused")}
    valid = {m: np.zeros((nd, N), dtype=bool) for m in ("head", "fused")}
    for d in range(nd):
        lab = L_src[d]
        folds = group_folds(src["t"][lab], src["gc"][lab], d, int(settings["folds"]))
        if folds is None:
            a, b = fit_kernel(K_ss[np.ix_(lab, lab)], src["t"][lab], hc)
            head, fused = K_es[:, lab] @ a + b, None
        else:
            head, fused = head_and_fused(K_ss[np.ix_(lab, lab)], K_es[:, lab], src["t"][lab], src["logit"][lab], ext["logit"], folds, hc, fc)
        scores["head"][d], valid["head"][d] = head, True
        if fused is not None:
            scores["fused"][d], valid["fused"][d] = fused, True
    out = _metrics(ext["t"], scores, {**valid, "answer": valid["head"]}, float(settings["specificity"]))
    if pair_budget:
        for n_ext in ext_draws["budgets"].tolist():
            if not evaluated(ext_draws, n_ext):
                continue
            Le = ext_draws[f"labeled_{n_ext}"]
            mask = np.array([~np.isin(ext["gc"], ext["gc"][Le[d]]) for d in range(min(nd, Le.shape[0]))]) & valid["fused"][:Le.shape[0]]
            fused = scores["fused"][:Le.shape[0]]
            out[f"paired_auc_fused_{n_ext}"] = auroc_batch(np.broadcast_to(ext["t"], mask.shape), np.where(mask, fused, 0.0), mask).astype(np.float32)
            out[f"paired_sens_fused_{n_ext}"] = np.array([sens_at_spec(ext["t"][mask[d]], fused[d, mask[d]], float(settings["specificity"])) if mask[d].any() else np.nan
                                                          for d in range(mask.shape[0])], dtype=np.float32)
    return out


def _task(job: Dict) -> str:
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        out: Dict[str, np.ndarray] = {}
        notes = []
        try:
            for n in job["budgets"]:
                L = job["draws"].get(f"labeled_{n}")
                if L is None or L.shape[0] == 0:
                    continue
                if job["kind"] == "source":
                    res = source_metrics(job["K_ss"], job["K_es"], job["src"], job["ext"], L, job["ext_draws"], int(n == job["pair_budget"]), job["settings"])
                else:
                    res = budget_metrics(job["K"], job["t"], job["logit"], job["gc"], L, job["settings"], job["nested"])
                out.update({f"{k}_{n}": v for k, v in res.items()})
                notes.append(f"n={n}")
        except FitFailure as e:
            raise RuntimeError(f"{job['label']}: a head refit on all labeled questions failed ({e}); the labeled draws guarantee 2 classes, so this is a defect") from e
        write_npz_atomic(job["path"], **out, **{f"_bp_{k}": np.array(v) for k, v in job["stamp"].items()})
    return f"{job['label']}: {', '.join(notes) or 'no evaluated budget'}"


def partial_current(path: str, stamp: Dict[str, str]) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            stored = {k[4:]: str(z[k]) for k in z.files if k.startswith("_bp_")}
    except (OSError, ValueError, KeyError):
        return False
    return all(stored.get(k) in (None, v) for k, v in stamp.items())


def _answers_identity(cfg: Dict, set_name: str, model: str) -> str:
    path = run_jsonl(cfg, set_name, model, "original")
    if not os.path.exists(path):
        raise MissingInput(f"{model} has no saved answers for {set_name}: {path}")
    st = os.stat(path)
    key = (path, int(st.st_size), int(st.st_mtime_ns))
    if key not in _IDENTITIES:
        _IDENTITIES[key] = digest_file(path)
    return _IDENTITIES[key]


def _stamp(cfg: Dict, model: str, set_name: str, finding: str, kind: str, extra: Dict) -> Dict[str, str]:
    h = cfg["heads"]
    base = {"stage": STAGE, "version": SOURCE_VERSION if kind == "source" else VERSION, "model": model, "set": set_name, "finding": finding, "kind": kind,
            "features": features_identity(cfg, model, set_name), "answers": _answers_identity(cfg, set_name, model),
            "draws": _digest(read_build_params(draws_npz(cfg, set_name, finding))), "heads": {k: h[k] for k in ("head_C", "fuse_C", "folds", "specificity")}}
    return {k: json.dumps(v, sort_keys=True) for k, v in {**base, **extra}.items()}


def plan_tasks(cfg: Dict, model: str) -> Tuple[List[Dict], List[str]]:
    part = os.path.join(fused_dir(cfg, model), "partial")
    settings, d = cfg["heads"], cfg["draws"]
    tasks, absent = [], []
    main = {}
    for m, f, _ in findings(cfg):
        main.setdefault(m, []).append(f)
    loaded: Dict[str, Tuple] = {}

    def feats(set_name):
        if set_name not in loaded:
            loaded[set_name] = standardized_features(cfg, model, set_name)
        return loaded[set_name]

    def add(kind, set_name, finding, budgets, build, extra):
        path = os.path.join(part, f"{set_name}__{finding}__{kind}.npz")
        stamp = _stamp(cfg, model, set_name, finding, kind, extra)
        if not partial_current(path, stamp):
            tasks.append({**build(), "kind": kind, "budgets": budgets, "settings": settings, "path": path, "stamp": stamp,
                          "label": f"{model} {set_name}/{finding} {kind}"})
        return path

    for set_name in list(main) + external_sets(cfg):
        is_main = set_name in main
        fs = set_findings(cfg, set_name)
        modality = str(read_manifest(cfg, set_name, usecols=["modality"])["modality"].iloc[0])
        for finding in fs:
            try:
                def own(set_name=set_name, finding=finding, is_main=is_main):
                    x = finding_inputs(cfg, model, set_name, finding, feats(set_name))
                    Z = x["Z"].astype(np.float64)
                    return {"K": Z @ Z.T, "t": x["t"], "logit": x["logit"], "gc": x["gc"], "draws": x["draws"], "nested": is_main}
                add("own", set_name, finding, [int(n) for n in (d["budgets"] if is_main else d["external_budgets"])], own, {})
                source = modality if not is_main and finding in main.get(modality, []) else None
                if source is not None:
                    def src(set_name=set_name, finding=finding, source=source):
                        s = finding_inputs(cfg, model, source, finding, feats(source))
                        e = finding_inputs(cfg, model, set_name, finding, feats(set_name))
                        Zs, Ze = s.pop("Z").astype(np.float64), e.pop("Z").astype(np.float64)
                        return {"K_ss": Zs @ Zs.T, "K_es": Ze @ Zs.T, "src": s, "ext": e, "draws": s["draws"], "ext_draws": e["draws"],
                                "pair_budget": int(cfg["e4"]["pair_budget"])}
                    add("source", set_name, finding, [int(n) for n in d["budgets"]], src,
                        {"source": source, "source_features": features_identity(cfg, model, source), "source_answers": _answers_identity(cfg, source, model),
                         "source_draws": _digest(read_build_params(draws_npz(cfg, source, finding))), "pair_budget": int(cfg["e4"]["pair_budget"])})
            except MissingInput as e:
                absent.append(f"{set_name}/{finding} ({e})")
    return tasks, absent


def set_findings(cfg: Dict, set_name: str) -> List[str]:
    fs = [f for m, f, _ in findings(cfg) if m == set_name]
    return fs or sorted(set(read_manifest(cfg, set_name, usecols=["finding"])["finding"]))


def merge_set(cfg: Dict, model: str, set_name: str) -> Optional[str]:
    part = os.path.join(fused_dir(cfg, model), "partial")
    names = [(f, kind) for f in set_findings(cfg, set_name) for kind in ("own", "source") if os.path.exists(os.path.join(part, f"{set_name}__{f}__{kind}.npz"))]
    if not names:
        return None
    out = {}
    for finding, kind in names:
        with np.load(os.path.join(part, f"{set_name}__{finding}__{kind}.npz"), allow_pickle=False) as z:
            out.update({f"{finding}__{kind}__{k}": z[k] for k in z.files})
    write_npz_atomic(fused_npz(cfg, model, set_name), **out)
    return fused_npz(cfg, model, set_name)


def main_fuse(cfg_path: str, model: str) -> None:
    from config.serde import read_config
    from joblib import Parallel, delayed
    from tqdm import tqdm
    cfg = read_config(cfg_path)[PROJECT]
    summary = os.path.join(fused_dir(cfg, model), "summary.csv")
    tag = f"{STAGE}_{model}"

    def build() -> None:
        tasks, absent = plan_tasks(cfg, model)
        workers = max(1, min(int(cfg["heads"]["workers"]), len(tasks)))
        if tasks:
            jobs = Parallel(n_jobs=workers, return_as="generator_unordered")(delayed(_task)(job) for job in tasks)
            for note in tqdm(jobs, total=len(tasks), desc=f"[{STAGE}] {model}", unit="finding"):
                append_status(status_path(cfg, STAGE), note)
        if absent:
            raise MissingInput(f"{model}: {len(absent)} finding(s) not ready, first {absent[0]}")
        sets = [s for s in dict.fromkeys(m for m, _, _ in findings(cfg))] + external_sets(cfg)
        rows = [{"set": s, "file": merge_set(cfg, model, s)} for s in sets]
        write_csv_atomic(pd.DataFrame(rows), summary)

    def valid() -> bool:
        return os.path.exists(summary) and not plan_current_gaps(cfg, model)

    params = {"stage": STAGE, "version": UNIT_VERSION, "model": model, "inputs": unit_identity(cfg, model)}
    run_build_units([(tag, lambda wait: run_build_unit(cfg, tag, summary, params, valid, build, wait=wait))], f"[{STAGE}] {model}")


def unit_identity(cfg: Dict, model: str) -> str:
    sets = [s for s in dict.fromkeys(m for m, _, _ in findings(cfg))] + external_sets(cfg)
    parts = {}
    for s in sets:
        try:
            parts[s] = [features_identity(cfg, model, s), _answers_identity(cfg, s, model)]
        except MissingInput as e:
            parts[s] = str(e)
    from heads.draws import draw_pairs
    draws = {os.path.basename(draws_npz(cfg, s, f)): _digest(read_build_params(draws_npz(cfg, s, f))) for s, f, _ in draw_pairs(cfg)}
    return _digest({"sets": parts, "draws": draws, "heads": cfg["heads"], "e4": cfg["e4"]})


def plan_current_gaps(cfg: Dict, model: str) -> List[str]:
    sets = [s for s in dict.fromkeys(m for m, _, _ in findings(cfg))] + external_sets(cfg)
    return [s for s in sets if not os.path.exists(fused_npz(cfg, model, s))]
