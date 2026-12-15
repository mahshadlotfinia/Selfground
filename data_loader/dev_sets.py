"""
data_loader/dev_sets.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data_loader.build_utils import cap_keys, capped_count, draw_capped
from data_loader.sets import SOURCES, dev_datasets, findings, group_cap, taught_on
from data_loader.source_inputs import partition_csv, read_manifest, read_partition
from Inference.resume_utils import (ClaimedElsewhere, GateFailure, MissingInput, append_status, digest_file, read_build_params, run_build_unit, run_build_units,
                                    status_path, write_csv_atomic)


PROJECT = "Selfground"
LABELS_VERSION = 1
SAMPLES_VERSION = 1
POOL_ONLY_VERSION = 2
ALL_VERSION = 2
LABEL_COLUMNS = ["case_id", "group_id", "cap_id", "image_path", "dataset", "finding", "label"]
POOL_COLUMNS = ["case_id", "group_id", "image_path", "dataset"]
SAMPLE_COLUMNS = ["role", "case_id", "group_id", "image_path", "dataset", "finding", "label"]


def _cfg(cfg_path: str) -> Dict:
    from config.serde import read_config
    return read_config(cfg_path)


def labels_csv(cfg: Dict, dataset: str) -> str:
    return os.path.join(cfg["outputs"]["dev_dir"], f"labels_{dataset}.csv")


def candidates_csv(cfg: Dict, dataset: str) -> str:
    return os.path.join(cfg["outputs"]["dev_dir"], f"pool_candidates_{dataset}.csv")


def label_check_csv(cfg: Dict, dataset: str) -> str:
    return os.path.join(cfg["outputs"]["dev_dir"], f"label_check_{dataset}.csv")


def sample_csv(cfg: Dict, dataset: str, seed: int, variant: str) -> str:
    return os.path.join(cfg["outputs"]["dev_dir"], "samples", f"{dataset}__seed{int(seed)}__{variant}.csv")


def _stable(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "big")


def _record_digest(path: str) -> str:
    return hashlib.blake2b(json.dumps(read_build_params(path), sort_keys=True).encode("utf-8"), digest_size=16).hexdigest()


def _checked_findings(cfg: Dict, dataset: str) -> List[Tuple[str, str, Dict]]:
    return [(m, f, fc) for m, f, fc in findings(cfg) if fc["dataset"] == dataset]


def _skipping(attempt, tag: str, skipped: List[str]):
    def run(wait: bool):
        try:
            return attempt(wait)
        except ClaimedElsewhere:
            raise
        except MissingInput as e:
            skipped.append(f"{tag}: {e}")
            return False
    return run


def _labels_params(cfg: Dict, dataset: str) -> Dict:
    from data_loader.source_inputs import manifest_csv
    checked = _checked_findings(cfg, dataset)
    return {"stage": "dev_labels", "version": LABELS_VERSION, "partition": digest_file(partition_csv(cfg, dataset)),
            "source": SOURCES[dataset].source_signature(cfg["datasets"][dataset]),
            "findings": {f: fc for _, f, fc in taught_on(cfg, dataset) + checked},
            "manifests": {m: digest_file(manifest_csv(cfg, m)) for m in sorted({m for m, _, _ in checked})}}


def _frame(pool: pd.DataFrame, finding: str, label: int, dataset: str) -> pd.DataFrame:
    return pd.DataFrame({"case_id": pool["case_id"].astype(str).to_numpy(), "group_id": pool["group_id"].astype(str).to_numpy(),
                         "cap_id": cap_keys(pool).astype(str), "image_path": pool["image_path"].astype(str).to_numpy(), "dataset": dataset,
                         "finding": finding, "label": int(label)}, columns=LABEL_COLUMNS)


def _pools(src, fcfg: Dict, part: pd.DataFrame, dcfg: Dict, dev: bool) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fn = src.dev_finding_pools if dev and hasattr(src, "dev_finding_pools") else src.finding_pools
    try:
        return fn(fcfg, part, dcfg)
    except (FileNotFoundError, OSError) as e:
        raise MissingInput(f"{src.DATASET}: a source file is absent on this machine ({e})")


def _label_check(cfg: Dict, dataset: str, part: pd.DataFrame, dcfg: Dict) -> pd.DataFrame:
    src, rows = SOURCES[dataset], []
    ev = part[part["partition"] == "eval"]
    for modality, finding, fcfg in _checked_findings(cfg, dataset):
        q = read_manifest(cfg, modality, usecols=["finding", "image_path", "label"])
        q = q[q["finding"] == finding]
        pos, neg = _pools(src, fcfg, ev, dcfg, dev=False)
        in_pos, in_neg = set(pos["image_path"].astype(str)), set(neg["image_path"].astype(str))
        lab = q["label"].astype(int).to_numpy()
        paths = q["image_path"].astype(str).to_numpy()
        ok = np.array([(p in in_pos and lab_ == 1) or (p in in_neg and lab_ == 0) for p, lab_ in zip(paths, lab)])
        rows.append({"modality": modality, "finding": finding, "questions": len(q), "reproduced": int(ok.sum()), "different": int((~ok).sum())})
    return pd.DataFrame(rows, columns=["modality", "finding", "questions", "reproduced", "different"])


def _build_labels(full: Dict, dataset: str) -> None:
    cfg = full[PROJECT]
    dcfg, src = cfg["datasets"][dataset], SOURCES[dataset]
    part = read_partition(cfg, dataset)
    dev = part[part["partition"] == "dev"]
    frames = []
    for _, finding, fcfg in taught_on(cfg, dataset):
        pos, neg = _pools(src, fcfg, dev, dcfg, dev=True)
        frames += [_frame(pos, finding, 1, dataset), _frame(neg, finding, 0, dataset)]
    try:
        cands = src.pool_rows(dcfg, dev) if hasattr(src, "pool_rows") else dev
    except (FileNotFoundError, OSError) as e:
        raise MissingInput(f"{dataset}: a source file is absent on this machine ({e})")
    cands = cands.assign(dataset=dataset)[POOL_COLUMNS].astype(str)
    check = _label_check(cfg, dataset, part, dcfg)
    write_csv_atomic(check, label_check_csv(cfg, dataset))
    write_csv_atomic(cands, candidates_csv(cfg, dataset))
    write_csv_atomic(pd.concat(frames, ignore_index=True), labels_csv(cfg, dataset))


def _labels_valid(cfg: Dict, dataset: str) -> bool:
    try:
        lab = pd.read_csv(labels_csv(cfg, dataset), low_memory=False, nrows=5)
        cand = pd.read_csv(candidates_csv(cfg, dataset), low_memory=False, nrows=5)
        chk = pd.read_csv(label_check_csv(cfg, dataset), low_memory=False)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return False
    return list(lab.columns) == LABEL_COLUMNS and len(lab) > 0 and list(cand.columns) == POOL_COLUMNS and len(cand) > 0 and "different" in chk.columns


def read_labels(cfg: Dict, dataset: str) -> pd.DataFrame:
    path = labels_csv(cfg, dataset)
    if not os.path.exists(path) or read_build_params(path) is None:
        raise MissingInput(f"the development labels of {dataset} are absent; run main_dev_labels")
    chk = pd.read_csv(label_check_csv(cfg, dataset), low_memory=False)
    if int(chk["different"].sum()):
        raise MissingInput(f"the label check of {dataset} found {int(chk['different'].sum())} question labels the copied rule does not reproduce")
    return pd.read_csv(path, low_memory=False, dtype={"case_id": str, "group_id": str, "cap_id": str, "image_path": str}, keep_default_na=False)


def main_dev_labels(cfg_path: str) -> None:
    full = _cfg(cfg_path)
    cfg = full[PROJECT]
    status = status_path(cfg, "dev_labels")
    attempts = [(f"dev_labels__{d}", (lambda wait, d=d: run_build_unit(cfg, f"dev_labels__{d}", labels_csv(cfg, d), _labels_params(cfg, d),
                                                                lambda: _labels_valid(cfg, d), lambda: _build_labels(full, d), wait=wait)))
                for d in dev_datasets(cfg)]
    skipped: List[str] = []
    run_build_units([(tag, _skipping(a, tag, skipped)) for tag, a in attempts], desc="[dev_labels]")
    bad = {}
    for d in dev_datasets(cfg):
        if os.path.exists(label_check_csv(cfg, d)):
            n = int(pd.read_csv(label_check_csv(cfg, d), low_memory=False)["different"].sum())
            if n:
                bad[d] = n
    append_status(status, f"done; skipped {len(skipped)}, label disagreements {bad or 'none'}")
    if bad:
        raise GateFailure(f"the label rules disagree with the labels of the question sets: {bad}")
    if skipped:
        raise MissingInput(f"{len(skipped)} development dataset(s) could not be read on this machine, first: {skipped[0]}")


def read_sample(cfg: Dict, dataset: str, seed: int, variant: str) -> pd.DataFrame:
    path = sample_csv(cfg, dataset, seed, variant)
    if read_build_params(path) is None:
        raise MissingInput(f"no sample of {dataset} for seed {seed} and variant {variant}; run main_dev_samples")
    return pd.read_csv(path, low_memory=False, dtype=str, keep_default_na=False)


def backbone_variants(cfg: Dict, backbone: str) -> List[str]:
    names = [v[0] for v in _variants(cfg)]
    return names if backbone == str(cfg["dev"]["e11_backbone"]) else ["main"]


def _variants(cfg: Dict) -> List[Tuple[str, object, int, bool]]:
    return [(str(name), n if str(n) == "all" else int(n), int(pool), bool(natural)) for name, n, pool, natural in cfg["dev"]["variants"]]


def _draw_key(cfg: Dict, variant: Tuple[str, object, int, bool]) -> str:
    main = next((v for v in _variants(cfg) if v[0] == "main"), None)
    return "main" if main is not None and (variant[1], variant[3]) == (main[1], main[3]) else variant[0]


def _smallest_cap(groups: np.ndarray, k: int) -> int:
    _, counts = np.unique(np.asarray(groups), return_counts=True)
    lo, hi = 1, int(counts.max())
    while lo < hi:
        mid = (lo + hi) // 2
        if int(np.minimum(counts, mid).sum()) >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _draw_all(cfg: Dict, lab: pd.DataFrame, rng: np.random.Generator) -> Tuple[pd.DataFrame, str]:
    by_label = [lab[lab["label"] == label].reset_index(drop=True) for label in (1, 0)]
    k = min(int(cfg["dev"]["all_per_class"]), len(by_label[0]), len(by_label[1]))
    if k < 1:
        return lab.iloc[0:0], f"{len(by_label[0])} positive and {len(by_label[1])} negative images leave no balanced sample"
    drawn = pd.concat([draw_capped(sub, k, _smallest_cap(cap_keys(sub), k), rng) for sub in by_label], ignore_index=True)
    note = f"{k} per class of {len(by_label[0])} positive and {len(by_label[1])} negative images" if k < max(len(by_label[0]), len(by_label[1])) else ""
    return drawn, note


def _draw_finding(cfg: Dict, fcfg: Dict, lab: pd.DataFrame, n, natural: bool, rng: np.random.Generator) -> Tuple[pd.DataFrame, str]:
    lab = lab.sort_values("case_id", kind="mergesort").reset_index(drop=True)
    if n == "all":
        return _draw_all(cfg, lab, rng)
    note = ""
    if natural:
        cap = 1 if capped_count(cap_keys(lab), 1) >= n else group_cap(cfg, fcfg, 0)
        k = min(n, capped_count(cap_keys(lab), cap))
        return draw_capped(lab, k, cap, rng), (f"{k} of {n} images" if k < n else "")
    parts = []
    for label, k in ((1, n // 2), (0, n - n // 2)):
        sub = lab[lab["label"] == label]
        cap = 1 if capped_count(cap_keys(sub), 1) >= k else group_cap(cfg, fcfg, label)
        got = min(k, capped_count(cap_keys(sub), cap))
        if got < k:
            note += f"{got} of {k} {'positive' if label else 'negative'} images available; "
        if got:
            parts.append(draw_capped(sub, got, cap, rng))
    return pd.concat(parts, ignore_index=True), note


def _draw_pool(cands: pd.DataFrame, exclude_cases: set, labeled_groups: set, size: int, rng: np.random.Generator) -> pd.DataFrame:
    c = cands[~cands["case_id"].isin(exclude_cases)].reset_index(drop=True)
    if not len(c):
        return c
    c = c.iloc[rng.permutation(len(c))].reset_index(drop=True)
    groups = c["group_id"].unique()
    order = dict(zip(groups, rng.permutation(len(groups))))
    c = c.assign(_shared=c["group_id"].isin(labeled_groups).astype(int), _rank=c.groupby("group_id").cumcount(), _order=c["group_id"].map(order))
    c = c.sort_values(["_shared", "_rank", "_order"], kind="mergesort").head(size)
    return c.drop(columns=["_shared", "_rank", "_order"])


def _build_sample(full: Dict, dataset: str, seed: int, variant: Tuple[str, object, int, bool]) -> None:
    cfg = full[PROJECT]
    name, n, pool_size, natural = variant
    labels = read_labels(cfg, dataset)
    cands = pd.read_csv(candidates_csv(cfg, dataset), low_memory=False, dtype=str, keep_default_na=False)
    rng = np.random.default_rng([int(seed), _stable(dataset), _stable(_draw_key(cfg, variant))])
    labeled, notes = [], []
    for _, finding, fcfg in taught_on(cfg, dataset):
        drawn, note = _draw_finding(cfg, fcfg, labels[labels["finding"] == finding], n, natural, rng)
        labeled.append(drawn.assign(role="labeled"))
        if note:
            notes.append(f"{finding}: {note}")
    lab = pd.concat(labeled, ignore_index=True)
    pool = _draw_pool(cands, set(lab["case_id"]), set(lab["group_id"]), pool_size, rng).assign(role="pool", finding="", label="")
    out = pd.concat([lab[SAMPLE_COLUMNS], pool[SAMPLE_COLUMNS]], ignore_index=True)
    write_csv_atomic(out, sample_csv(cfg, dataset, seed, name))


def main_dev_samples(cfg_path: str) -> None:
    full = _cfg(cfg_path)
    cfg = full[PROJECT]
    attempts = []
    for d in dev_datasets(cfg):
        for seed in cfg["dev"]["seeds"]:
            for v in _variants(cfg):
                tag = f"dev_samples__{d}__seed{seed}__{v[0]}"

                def params(d=d, seed=seed, v=v):
                    version = POOL_ONLY_VERSION if v[0] != "main" and _draw_key(cfg, v) == "main" else ALL_VERSION if v[1] == "all" else SAMPLES_VERSION
                    out = {"stage": "dev_samples", "version": version, "labels": _record_digest(labels_csv(cfg, d)), "candidates": digest_file(candidates_csv(cfg, d)),
                           "seed": int(seed), "variant": list(v)}
                    return {**out, "all_per_class": int(cfg["dev"]["all_per_class"])} if v[1] == "all" else out

                def attempt(wait, d=d, seed=seed, v=v, tag=tag, params=params):
                    if read_build_params(labels_csv(cfg, d)) is None:
                        raise MissingInput(f"the development labels of {d} are absent; run main_dev_labels")
                    path = sample_csv(cfg, d, seed, v[0])
                    return run_build_unit(cfg, tag, path, params(), lambda: os.path.getsize(path) > 0, lambda: _build_sample(full, d, seed, v), wait=wait)
                attempts.append((tag, attempt))
    skipped: List[str] = []
    run_build_units([(tag, _skipping(a, tag, skipped)) for tag, a in attempts], desc="[dev_samples]")
    if skipped:
        raise MissingInput(f"{len(skipped)} sample(s) wait for their development labels, first: {skipped[0]}")
