"""
heads/draws.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data_loader.sets import findings
from data_loader.source_inputs import external_sets, manifest_csv, read_manifest
from Inference.resume_utils import MissingInput, append_status, digest_file, read_build_params, run_build_unit, run_build_units, status_path, write_npz_atomic


PROJECT = "Selfground"
VERSION = 1
STAGE = "draws"


def _stable(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "big")


def draws_npz(cfg: Dict, set_name: str, finding: str) -> str:
    return os.path.join(cfg["outputs"]["draws_dir"], f"{set_name}__{finding}.npz")


def draw_pairs(cfg: Dict) -> List[Tuple[str, str, List[int]]]:
    d = cfg["draws"]
    pairs = [(m, f, [int(n) for n in d["budgets"]]) for m, f, _ in findings(cfg)]
    for set_name in external_sets(cfg):
        for f in sorted(set(read_manifest(cfg, set_name, usecols=["finding"])["finding"])):
            pairs.append((set_name, f, [int(n) for n in d["external_budgets"]]))
    return pairs


def finding_questions(cfg: Dict, set_name: str, finding: str) -> pd.DataFrame:
    q = read_manifest(cfg, set_name, usecols=["question_id", "finding", "case_id", "group_id", "label"])
    q = q[q["finding"] == finding].sort_values("question_id", kind="mergesort").reset_index(drop=True)
    if q.empty:
        raise ValueError(f"{set_name} has no question of the finding {finding}")
    return q[["question_id", "case_id", "group_id", "label"]].assign(label=q["label"].astype(int))


def group_draw(starts: np.ndarray, sizes: np.ndarray, members: np.ndarray, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    order = rng.permutation(sizes.size)
    total = np.cumsum(sizes[order])
    k = int(np.searchsorted(total, n))
    whole = order[:k]
    taken = np.concatenate([members[starts[g]:starts[g] + sizes[g]] for g in whole]) if k else np.zeros(0, dtype=np.int64)
    need = n - (int(total[k - 1]) if k else 0)
    last = members[starts[order[k]]:starts[order[k]] + sizes[order[k]]]
    part = last if need >= last.size else rng.choice(last, size=need, replace=False)
    return np.sort(np.concatenate([taken, part])), order[:k + 1]


def make_draws(q: pd.DataFrame, n: int, settings: Dict, seed: Tuple[int, ...]) -> Dict:
    labels = q["label"].to_numpy()
    codes, groups = pd.factorize(q["group_id"], sort=True)
    order = np.argsort(codes, kind="mergesort")
    sizes = np.bincount(codes, minlength=len(groups))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    n_draws, min_test, min_class = int(settings["n_draws"]), int(settings["min_test"]), int(settings["min_per_class"])
    if len(q) - n < min_test:
        return {"labeled": np.zeros((0, n), np.int32), "n_test": np.zeros(0, np.int32), "attempts": 0,
                "reason": f"{len(q)} questions leave fewer than {min_test} test questions after {n}"}
    rng = np.random.default_rng(list(seed))
    labeled, n_test, attempts = [], [], 0
    while len(labeled) < n_draws and attempts < int(settings["max_attempts"]):
        attempts += 1
        idx, taken = group_draw(starts, sizes, order, n, rng)
        test = len(q) - int(sizes[taken].sum())
        y = labels[idx]
        if test >= min_test and (y == 1).sum() >= min_class and (y == 0).sum() >= min_class:
            labeled.append(idx)
            n_test.append(test)
    if len(labeled) < n_draws:
        return {"labeled": np.zeros((0, n), np.int32), "n_test": np.zeros(0, np.int32), "attempts": attempts,
                "reason": f"{len(labeled)} of {attempts} draws met the minimum of {min_test} test questions and {min_class} questions per class"}
    return {"labeled": np.asarray(labeled, dtype=np.int32), "n_test": np.asarray(n_test, dtype=np.int32), "attempts": attempts, "reason": ""}


def read_draws(cfg: Dict, set_name: str, finding: str) -> Dict:
    path = draws_npz(cfg, set_name, finding)
    if read_build_params(path) is None:
        raise MissingInput(f"no draws of {set_name}/{finding}; run main_draws")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _params(cfg: Dict, set_name: str, finding: str, budgets: List[int]) -> Dict:
    d = cfg["draws"]
    return {"stage": STAGE, "version": VERSION, "set": set_name, "finding": finding, "budgets": budgets, "manifest": digest_file(manifest_csv(cfg, set_name)),
            **{k: int(d[k]) for k in ("seed", "n_draws", "min_test", "min_per_class", "max_attempts")}}


def _build(cfg: Dict, set_name: str, finding: str, budgets: List[int]) -> None:
    q = finding_questions(cfg, set_name, finding)
    out = {"question_ids": q["question_id"].to_numpy().astype(str), "case_ids": q["case_id"].to_numpy().astype(str),
           "groups": q["group_id"].to_numpy().astype(str), "labels": q["label"].to_numpy().astype(np.int8), "budgets": np.asarray(budgets, dtype=np.int32)}
    notes = []
    for n in budgets:
        r = make_draws(q, n, cfg["draws"], (int(cfg["draws"]["seed"]), _stable(set_name), _stable(finding), n))
        out.update({f"labeled_{n}": r["labeled"], f"n_test_{n}": r["n_test"], f"attempts_{n}": np.array(r["attempts"]), f"reason_{n}": np.array(r["reason"])})
        notes.append(f"n={n}: " + (f"{len(r['labeled'])} draws in {r['attempts']} attempts" if not r["reason"] else f"none ({r['reason']})"))
    write_npz_atomic(draws_npz(cfg, set_name, finding), **out)
    append_status(status_path(cfg, STAGE), f"{set_name}/{finding} ({len(q)} questions): " + "; ".join(notes))


def evaluated(draws: Dict, n: int) -> bool:
    return f"labeled_{n}" in draws and draws[f"labeled_{n}"].shape[0] > 0


def main_draws(cfg_path: str) -> None:
    from config.serde import read_config
    cfg = read_config(cfg_path)[PROJECT]
    attempts = []
    for set_name, finding, budgets in draw_pairs(cfg):
        tag = f"{STAGE}__{set_name}__{finding}"

        def attempt(wait, set_name=set_name, finding=finding, budgets=budgets, tag=tag):
            path = draws_npz(cfg, set_name, finding)
            return run_build_unit(cfg, tag, path, _params(cfg, set_name, finding, budgets), lambda: os.path.getsize(path) > 0,
                                  lambda: _build(cfg, set_name, finding, budgets), wait=wait)
        attempts.append((tag, attempt))
    run_build_units(attempts, desc=f"[{STAGE}]")
