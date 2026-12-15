"""
analysis/without_labels.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import json
import os
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from analysis.answer_stats import (METRICS, EvalSet, GroupedRows, binary_paired_test, diff_row, finding_blocks, joint_fdr, level_row, over_seeds,
                                   runs_of, answer_inputs, tables, write_table)
from data_loader.sets import SOURCES, modality_sets, role, taught_on
from data_loader.source_inputs import benchmark_sets, read_answers, read_manifest
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path


PROJECT = "Selfground"
VERSION = 2


def taught_negative_images(cfg: Dict, dataset: str) -> Optional[Set[str]]:
    from data_loader.dev_sets import _pools
    from data_loader.source_inputs import read_partition
    taught = taught_on(cfg, dataset)
    if not taught or dataset not in SOURCES:
        return None
    part = read_partition(cfg, dataset)
    part = part[part["partition"] == "eval"]
    negative: Optional[Set[str]] = None
    for _, _, fcfg in taught:
        _, neg = _pools(SOURCES[dataset], fcfg, part, cfg["datasets"][dataset], dev=False)
        paths = set(neg["image_path"].astype(str))
        negative = paths if negative is None else negative & paths
    return negative


def _untaught(cfg: Dict, es: EvalSet, b: str, rows: List[Dict], missing: List[str]) -> None:
    blocks = finding_blocks(cfg)
    frozen, trained = es.p(b), [es.p(r) for r in runs_of(cfg, b, "main")]
    if frozen is None or any(t is None for t in trained):
        missing.append(f"{b}/{es.set}/untaught")
        return
    ident = {"backbone": b, "set": es.set, "modality": es.modality}
    for f in [f for f in es.findings() if role(blocks[f]) == "untaught"]:
        scopes = {"all": None}
        try:
            negatives = taught_negative_images(cfg, str(blocks[f]["dataset"]))
        except MissingInput as e:
            missing.append(f"{es.set}/{f}: {e}")
            negatives = None
        if negatives is not None:
            keep = es.q["image_path"].astype(str).isin(negatives).to_numpy()
            if len(np.unique(es.y[es.rows(f, keep)])) == 2:
                scopes["negative_for_every_taught_finding"] = keep
        for (scope, keep), (key, metric) in ((sc, mt) for sc in scopes.items() for mt in METRICS.items()):
            n, strict = int(len(es.rows(f, keep))), scope == "all" and key == "auroc"
            fr, tr = over_seeds([es.macro(frozen, [f], keep, key)]), over_seeds([es.macro(t, [f], keep, key) for t in trained])
            base = {**ident, "finding": f, "scope": scope, "metric": metric}
            rows += [{**base, "quantity": "frozen", **level_row(fr, n, "proportion", f"{b}/{f}/{scope}/frozen/{key}", strict=strict)},
                     {**base, "quantity": "trained", **level_row(tr, n, "proportion", f"{b}/{f}/{scope}/trained/{key}", strict=strict)},
                     {**base, "quantity": "trained_minus_frozen", "family": "without_labels" if strict else "E10",
                      **diff_row(tr, fr, n, f"{b}/{f}/{scope}/difference/{key}", strict=strict), "p_raw": es.auroc_perm_p(trained, [frozen], [f], keep, key)}]


def benchmark_correct(cfg: Dict, a: pd.DataFrame) -> np.ndarray:
    from inference.parser import parse_option
    out = []
    for p, ans, ref, lab in zip(a["p_yes"], a["answer"], a["reference"], a["label"]):
        if p is not None and pd.notna(p):
            out.append(float((float(p) >= 0.5) == (int(lab) == 1)))
        else:
            out.append(float(parse_option(ans, json.loads(ref)["options"], cfg["parser"]) == int(lab)))
    return np.asarray(out)


def option_named(cfg: Dict, a: pd.DataFrame) -> np.ndarray:
    from inference.parser import parse_option
    return np.array([np.nan if p is not None and pd.notna(p) else float(parse_option(ans, json.loads(ref)["options"], cfg["parser"]) >= 0)
                     for p, ans, ref in zip(a["p_yes"], a["answer"], a["reference"])])


class Benchmark:

    def __init__(self, cfg: Dict, bench: str):
        q = read_manifest(cfg, bench, usecols=["question_id", "kind", "label", "group_id"]).set_index("question_id").sort_index()
        self.cfg, self.bench, self.q = cfg, bench, q
        self.options = (q["kind"].astype(str) == "options").to_numpy()
        self.g = GroupedRows(q["group_id"].astype(str).to_numpy())

    def answers(self, label: str) -> Optional[pd.DataFrame]:
        from inference.answers import read_model_answers
        try:
            return read_model_answers(self.cfg, label, "benchmarks", self.bench).set_index("qid").loc[self.q.index].reset_index()
        except MissingInput:
            return None

    def correct(self, label: str) -> Optional[np.ndarray]:
        a = self.answers(label)
        return None if a is None else benchmark_correct(self.cfg, a)

    def frozen_reference(self, backbone: str, in_process: np.ndarray) -> np.ndarray:
        if not self.options.any():
            return in_process
        saved = read_answers(self.cfg, self.bench, backbone, "original", self.q.index.tolist())
        lost = int((~saved["has_record"].to_numpy() & self.options).sum())
        if lost:
            raise MissingInput(f"{backbone} has no saved answer for {lost} multiple-choice questions of {self.bench}")
        ok = (saved["parsed_answer"].to_numpy(dtype=float) == self.q["label"].astype(int).to_numpy()).astype(float)
        return np.where(self.options, ok, in_process)

    def saved_option_named(self, backbone: str) -> np.ndarray:
        saved = read_answers(self.cfg, self.bench, backbone, "original", self.q.index.tolist())
        return np.where(self.options, (saved["parsed_answer"].to_numpy(dtype=float) >= 0).astype(float), np.nan)


def _benchmarks(cfg: Dict, bench: Benchmark, b: str, rows: List[Dict], missing: List[str]) -> None:
    labels = {"frozen": [b], "trained": runs_of(cfg, b, "main")}
    answers = {k: [bench.answers(x) for x in xs] for k, xs in labels.items()}
    if any(a is None for v in answers.values() for a in v):
        missing.append(f"{b}/{bench.bench}")
        return
    in_process = benchmark_correct(cfg, answers["frozen"][0])
    try:
        correct = {"frozen": [bench.frozen_reference(b, in_process)], "trained": [benchmark_correct(cfg, a) for a in answers["trained"]],
                   "frozen_in_process": [in_process]}
    except MissingInput as e:
        missing.append(f"{b}/{bench.bench}: {e}")
        return
    g, everything, n = bench.g, np.ones(len(bench.q), dtype=bool), len(bench.q)
    m = {k: over_seeds([g.rate(c, everything) for c in v]) for k, v in correct.items()}
    reference = "saved zero-shot answers" if bench.options.all() else ("in-process answers" if not bench.options.any() else "mixed")
    ident = {"backbone": b, "benchmark": bench.bench, "frozen_reference": reference}
    rows += [{**ident, "quantity": f"accuracy_{k}", **level_row(m[k], n, "proportion", f"{b}/{bench.bench}/{k}")} for k in m]
    test = binary_paired_test(correct["trained"], correct["frozen"][0], everything, g.groups)
    rows.append({**ident, "quantity": "accuracy_trained_minus_frozen", "family": "E10", "test": test["test"], "p_raw": test["p_raw"],
                 **diff_row(m["trained"], m["frozen"], n, f"{b}/{bench.bench}/difference")})
    if bench.options.any():
        named = {"frozen": [bench.saved_option_named(b)], "frozen_in_process": [option_named(cfg, answers["frozen"][0])],
                 "trained": [option_named(cfg, a) for a in answers["trained"]]}
        n_mc = int(bench.options.sum())
        for k, v in named.items():
            share = over_seeds([g.rate(1.0 - np.nan_to_num(x), bench.options) for x in v])
            rows.append({**ident, "quantity": f"share_without_option_{k}", **level_row(share, n_mc, "proportion", f"{b}/{bench.bench}/no option {k}", strict=False)})


@single_shot_line("without_labels", answer_inputs, version=VERSION)
def main_without_labels(cfg_path: str) -> None:
    from config.serde import read_config
    from tqdm import tqdm
    cfg = read_config(cfg_path)[PROJECT]
    untaught, benchmarks, missing = [], [], []
    for set_name in tqdm(modality_sets(cfg), desc="[E10]", unit="set"):
        es = EvalSet(cfg, set_name, "main")
        for b in cfg["backbones"]:
            _untaught(cfg, es, b, untaught, missing)
    for name in benchmark_sets(cfg):
        bench = Benchmark(cfg, name)
        for b in cfg["backbones"]:
            _benchmarks(cfg, bench, b, benchmarks, missing)
    joint_fdr(untaught, benchmarks)
    out = tables(cfg)
    write_table(untaught, os.path.join(out, "e10_untaught.csv"), None)
    write_table(benchmarks, os.path.join(out, "e10_benchmarks.csv"), None)
    append_status(status_path(cfg, "without_labels"), f"E10: {len(untaught)} rows of the findings without labels, {len(benchmarks)} benchmark rows")
    if missing:
        raise MissingInput(f"{len(missing)} parts lack their inputs, first {missing[0]}; the tables cover the others")
