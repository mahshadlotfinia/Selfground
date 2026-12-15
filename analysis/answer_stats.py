"""
analysis/answer_stats.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.fused_answers import METRICS as DRAW_METRICS
from data_loader.sets import findings, modality_sets
from data_loader.source_inputs import external_sets, manifest_csv, read_manifest
from Inference.report_utils import metric_from_replicates
from Inference.resume_utils import MissingInput
from Inference.stats_utils import (BOOT_SEED, N_BOOT, N_PERM, auroc_batch, cluster_weights, midrank_rows, sens_at_spec_rows, weighted_auroc, weighted_rate,
                                   weighted_sens_at_spec)
from training.runs import enumerate_runs, run_dir


PROJECT = "Selfground"
METRICS = {"auroc": dict(DRAW_METRICS)["auc"], "sens": dict(DRAW_METRICS)["sens"]}


def tables(cfg: Dict) -> str:
    return cfg["outputs"]["tables_dir"]


def runs_of(cfg: Dict, backbone: str, setting: str) -> List[str]:
    return [rid for rid, b, s, _ in enumerate_runs(cfg) if b == backbone and s == setting]


def seed_of(cfg: Dict, run_id: str) -> int:
    return next(k for rid, _, _, k in enumerate_runs(cfg) if rid == run_id)


def size_pairs(cfg: Dict) -> List[Tuple[str, str, str]]:
    out = [(str(name), str(models[0]), str(models[-1])) for name, role, models in cfg["comparisons"]["series"] if role == "primary" and models[0] in cfg["backbones"]]
    return out + [(f"{a} and {b}", str(a), str(b)) for a, b in cfg["comparisons"]["further"] if a in cfg["backbones"]]


def answer_inputs(cfg: Dict) -> List[str]:
    from data_loader.downloads import new_manifest_csv
    from data_loader.source_inputs import benchmark_sets, run_jsonl
    from features.extract import features_npz
    from Inference.answers import model_label_kind, answers_jsonl
    from Inference.tasks import extra_tasks, task_units
    from training.teacher import teacher_npz
    files: List[str] = []
    extra = extra_tasks(cfg)
    for label in list(cfg["backbones"]) + [rid for rid, *_ in enumerate_runs(cfg)]:
        kind = model_label_kind(cfg, label)
        setting = "main" if kind["run"] is None else kind["plan"]["setting"]
        units = task_units(cfg, setting != "main") + task_units(cfg, False, True) + (task_units(cfg, False, only=extra[setting]) if setting in extra else [])
        files += [answers_jsonl(cfg, label, t, s) for t, s in units]
    files += [os.path.join(run_dir(cfg, rid), "done.flag") for rid, *_ in enumerate_runs(cfg)]
    files += [teacher_npz(cfg, b, "main", "fused", int(k)) for b in cfg["backbones"] for k in cfg["dev"]["seeds"]]
    sets = modality_sets(cfg) + external_sets(cfg)
    files += [features_npz(cfg, b, s) for b in cfg["backbones"] for s in sets] + [manifest_csv(cfg, s) for s in sets]
    files += [new_manifest_csv(cfg, s) for s in cfg["new_externals"]["sets"]]
    files += [run_jsonl(cfg, s, large, "original") for s in sets for _, _, large in size_pairs(cfg)]
    files += [run_jsonl(cfg, b, m, "original") for b in benchmark_sets(cfg) for m in cfg["backbones"]] + [manifest_csv(cfg, b) for b in benchmark_sets(cfg)]
    return files + [cfg["inputs"]["indication_case_set"], cfg["inputs"]["reader_cases_csv"]]


def finding_blocks(cfg: Dict) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for _, f, fc in findings(cfg):
        if f in out:
            raise ValueError(f"the finding name {f} is used in 2 modalities")
        out[f] = fc
    return out


class Metric(NamedTuple):
    point: float
    reps: np.ndarray
    seeds: Tuple[float, ...]


def over_seeds(parts: Sequence[Tuple[float, np.ndarray]]) -> Optional[Metric]:
    if not parts or any(p is None for p in parts):
        return None
    return Metric(float(np.mean([p for p, _ in parts])), np.mean(np.vstack([r for _, r in parts]), axis=0), tuple(float(p) for p, _ in parts))


def level_row(m: Metric, n: int, unit: str, what: str, strict: bool = True) -> Dict:
    return {**metric_from_replicates(m.reps, n, unit, what, strict=strict), "point_raw": m.point, "n_seeds": len(m.seeds), "seed_min_raw": min(m.seeds),
            "seed_max_raw": max(m.seeds)}


def diff_row(a: Metric, b: Metric, n: int, what: str, strict: bool = True) -> Dict:
    d = a.reps - b.reps
    finite = d[np.isfinite(d)]
    return {**metric_from_replicates(d, n, "difference", what, strict=strict), "point_raw": a.point - b.point,
            "lower_bound_95_raw": float(np.percentile(finite, 5)) if finite.size else np.nan}


class GroupedRows:

    def __init__(self, groups: Sequence):
        self.groups = np.asarray([str(g) for g in groups], dtype=object)
        self.codes = np.unique(self.groups, return_inverse=True)[1].ravel()
        self._weights, self._signs = None, None

    @property
    def W(self) -> np.ndarray:
        if self._weights is None:
            self._weights = cluster_weights(self.groups, N_BOOT, BOOT_SEED)
        return self._weights

    @property
    def signs(self) -> np.ndarray:
        if self._signs is None:
            self._signs = np.random.RandomState(BOOT_SEED).random_sample((N_PERM, int(self.codes.max()) + 1)) < 0.5
        return self._signs

    def rate(self, values: np.ndarray, mask: np.ndarray) -> Tuple[float, np.ndarray]:
        return weighted_rate(values, mask, self.W)

    def linear_perm_p(self, diff: np.ndarray, weight: np.ndarray) -> float:
        contrib = np.where(weight != 0, weight * np.nan_to_num(diff), 0.0)
        flip = np.where(self.signs[:, self.codes], -1.0, 1.0)
        return perm_p(float(contrib.sum()), flip @ contrib)


class EvalSet(GroupedRows):

    def __init__(self, cfg: Dict, set_name: str, kind: str = "main"):
        if kind == "new_external":
            from data_loader.downloads import read_new_manifest
            q = read_new_manifest(cfg, set_name)
        else:
            q = read_manifest(cfg, set_name, usecols=["question_id", "modality", "finding", "case_id", "group_id", "label", "image_path"])
        self.cfg, self.set, self.kind = cfg, set_name, kind
        self.task = {"main": "eval", "external": "external", "new_external": "new_external"}[kind]
        self.q = q.sort_values("question_id", kind="mergesort").reset_index(drop=True)
        super().__init__(self.q["group_id"].astype(str).to_numpy())
        self.y = self.q["label"].astype(int).to_numpy()
        self.modality = str(self.q["modality"].iloc[0])
        self.spec = float(cfg["heads"]["specificity"])
        self._answers: Dict[Tuple[str, str], Optional[pd.DataFrame]] = {}
        self._finding_rows: Dict[str, np.ndarray] = {}

    def rows(self, finding: str, keep: Optional[np.ndarray] = None) -> np.ndarray:
        if finding not in self._finding_rows:
            self._finding_rows[finding] = self.q["finding"].to_numpy() == finding
        m = self._finding_rows[finding]
        return np.flatnonzero(m if keep is None else m & keep)

    def findings(self, which: Optional[Sequence[str]] = None) -> List[str]:
        fs = sorted(set(self.q["finding"]))
        return [f for f in fs if which is None or f in which]

    def answers(self, label: str, task: Optional[str] = None) -> Optional[pd.DataFrame]:
        from Inference.answers import read_model_answers
        key = (label, task or self.task)
        if key not in self._answers:
            try:
                self._answers[key] = read_model_answers(self.cfg, label, key[1], self.set).set_index("qid")
            except MissingInput:
                self._answers[key] = None
        return self._answers[key]

    def p(self, label: str, task: Optional[str] = None, complete: bool = True) -> Optional[np.ndarray]:
        a = self.answers(label, task)
        if a is None:
            return None
        p = pd.to_numeric(a["p_yes"].reindex(self.q["question_id"]), errors="coerce").to_numpy(dtype=float)
        if complete and not np.all(np.isfinite(p)):
            raise ValueError(f"{label} has {int((~np.isfinite(p)).sum())} questions of {self.set} ({task or self.task}) without a finite P(Yes)")
        return p

    def saved_p(self, model: str) -> np.ndarray:
        from data_loader.source_inputs import read_answers
        p = read_answers(self.cfg, self.set, model, "original", self.q["question_id"].tolist())["p_yes"].to_numpy(dtype=float)
        if not np.all(np.isfinite(p)):
            raise ValueError(f"{model} has {int((~np.isfinite(p)).sum())} questions of {self.set} without a saved P(Yes)")
        return p

    def auroc(self, scores: np.ndarray, f: str, keep: Optional[np.ndarray] = None, metric: str = "auroc") -> Tuple[float, np.ndarray]:
        idx = self.rows(f, keep)
        if metric == "sens":
            return float(sens_at_spec_rows(self.y[idx], scores[idx], self.spec)[0]), weighted_sens_at_spec(self.y[idx], scores[idx], self.W[:, idx], self.spec)
        return float(auroc_batch(self.y[idx], scores[idx])[0]), weighted_auroc(self.y[idx], scores[idx], self.W[:, idx])

    def macro(self, scores: Optional[np.ndarray], fs: Sequence[str], keep: Optional[np.ndarray] = None, metric: str = "auroc") -> Optional[Tuple[float, np.ndarray]]:
        if scores is None or not fs:
            return None
        parts = [self.auroc(scores, f, keep, metric) for f in fs]
        return float(np.mean([p for p, _ in parts])), np.mean(np.vstack([r for _, r in parts]), axis=0)

    def auroc_perm_p(self, a_seeds: Sequence[np.ndarray], b_seeds: Sequence[np.ndarray], fs: Sequence[str], keep: Optional[np.ndarray] = None,
                     metric: str = "auroc") -> float:
        obs, null = [], []
        for f in fs:
            idx = self.rows(f, keep)
            ra = np.mean([midrank_rows(s[idx]) for s in a_seeds], axis=0) / idx.size
            rb = np.mean([midrank_rows(s[idx]) for s in b_seeds], axis=0) / idx.size
            swap = self.signs[:, self.codes[idx]]
            if metric == "sens":
                null.append(sens_at_spec_rows(self.y[idx], np.where(swap, rb, ra), self.spec) - sens_at_spec_rows(self.y[idx], np.where(swap, ra, rb), self.spec))
                obs.append(float(sens_at_spec_rows(self.y[idx], ra, self.spec)[0] - sens_at_spec_rows(self.y[idx], rb, self.spec)[0]))
                continue
            tt = np.broadcast_to(self.y[idx], swap.shape)
            null.append(auroc_batch(tt, np.where(swap, rb, ra)) - auroc_batch(tt, np.where(swap, ra, rb)))
            obs.append(float(auroc_batch(self.y[idx], ra)[0] - auroc_batch(self.y[idx], rb)[0]))
        return perm_p(float(np.mean(obs)), np.mean(np.vstack(null), axis=0))


def binary_seeds_test(a: Sequence[np.ndarray], b: Sequence[np.ndarray], mask: np.ndarray, groups: np.ndarray) -> Dict:
    from Inference.stats_utils import exact_sign_flip
    d = len(b) * np.sum(np.vstack(a), axis=0) - len(a) * np.sum(np.vstack(b), axis=0)
    return exact_sign_flip(d[mask], np.asarray(groups)[mask])


def binary_paired_test(trained: Sequence[np.ndarray], frozen: np.ndarray, mask: np.ndarray, groups: np.ndarray) -> Dict:
    return binary_seeds_test(trained, [np.asarray(frozen, dtype=float)], mask, groups)


def perm_p(observed: float, null: np.ndarray) -> float:
    if not np.isfinite(observed):
        return np.nan
    return (1.0 + float(np.sum(np.abs(null) >= abs(observed) - 1e-12))) / (1.0 + null.size)


def macro_rate(es: EvalSet, values: Callable[[str], np.ndarray], masks: Callable[[str, int], np.ndarray], fs: Sequence[str], sign: Dict[int, float]) -> Optional[Tuple[float, np.ndarray]]:
    parts = []
    for f in fs:
        point, reps = 0.0, np.zeros(N_BOOT)
        for part, s in sign.items():
            m = masks(f, part)
            if not m.any():
                return None
            p, r = es.rate(values(f), m)
            point, reps = point + s * p, reps + s * r
        parts.append((point, reps))
    if not parts:
        return None
    return float(np.mean([p for p, _ in parts])), np.mean(np.vstack([r for _, r in parts]), axis=0)


def rate_weights(es: EvalSet, masks: Callable[[str, int], np.ndarray], fs: Sequence[str], sign: Dict[int, float]) -> np.ndarray:
    w = np.zeros(len(es.q))
    for f in fs:
        for part, s in sign.items():
            m = masks(f, part)
            w[m] += s / (m.sum() * len(fs))
    return w


def joint_fdr(*tables: List[Dict]) -> None:
    from Inference.stats_utils import bh_fdr
    families: Dict[str, List[Dict]] = {}
    for row in (r for t in tables for r in t):
        if row.get("family") and "p_raw" in row:
            families.setdefault(row["family"], []).append(row)
    for rows in families.values():
        for row, q in zip(rows, bh_fdr(np.array([r["p_raw"] for r in rows], dtype=float))):
            row["p_fdr"], row["significant_fdr05"] = float(q), bool(np.isfinite(q) and q < 0.05)


def write_table(rows: List[Dict], path: str, family_col: Optional[str] = "family") -> pd.DataFrame:
    from Inference.report_utils import add_fdr
    from Inference.resume_utils import write_csv_if_changed
    table = pd.DataFrame(rows)
    if len(table) and "p_raw" in table and family_col:
        table = add_fdr(table, family_cols=[family_col])
    write_csv_if_changed(table, path)
    return table
