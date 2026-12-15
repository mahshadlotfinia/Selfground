"""
analysis/training_settings.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Dict, List, Set

import numpy as np

from analysis.answer_stats import (METRICS, EvalSet, GroupedRows, Metric, binary_seeds_test, diff_row, finding_blocks, joint_fdr, level_row,
                                   macro_rate, over_seeds, rate_weights, runs_of, answer_inputs, tables, write_table)
from analysis.image_replacement import swap_answers
from analysis.referral_text import comprehension_hits, indication_pairs, negative_masks, referral_p, yes_changes
from analysis.without_labels import Benchmark, benchmark_correct
from analysis.settings_and_readers import reader_answers, reader_correct, reader_groups, reader_kept
from data_loader.sets import modality_sets, role
from data_loader.source_inputs import benchmark_sets, external_sets
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path


PROJECT = "Selfground"
VERSION = 3


@single_shot_line("training_settings", answer_inputs, version=VERSION)
def main_training_settings(cfg_path: str) -> None:
    from config.serde import read_config
    from tqdm import tqdm
    cfg = read_config(cfg_path)[PROJECT]
    settings = list(cfg["training"]["comparisons"])
    rows, missing = [], []
    sets = [(s, "main") for s in modality_sets(cfg)] + [(s, "external") for s in external_sets(cfg)]
    for set_name, kind in tqdm(sets, desc="[E9]", unit="set"):
        es = EvalSet(cfg, set_name, kind)
        fs = es.findings()
        for b in cfg["training"]["comparison_backbones"]:
            ident = {"backbone": b, "set": set_name, "modality": es.modality, "set_kind": kind}
            main_p, frozen_p = [es.p(r) for r in runs_of(cfg, b, "main")], es.p(b)
            if frozen_p is None or any(x is None for x in main_p):
                missing.append(f"{b}/{set_name}/main")
                continue
            for c in settings:
                c_p = [es.p(r) for r in runs_of(cfg, b, c)]
                if any(x is None for x in c_p):
                    missing.append(f"{b}/{set_name}/{c}")
                    continue
                for key, metric in METRICS.items():
                    main = over_seeds([es.macro(x, fs, None, key) for x in main_p])
                    frozen = over_seeds([es.macro(frozen_p, fs, None, key)])
                    other = over_seeds([es.macro(x, fs, None, key) for x in c_p])
                    rule = key == "auroc"
                    base = {**ident, "setting": c, "metric": metric}
                    rows += [{**base, "quantity": "level", **level_row(other, len(es.q), "proportion", f"{b}/{set_name}/{c}/{key}", strict=rule)},
                             {**base, "quantity": "main_minus_setting", "family": "supervised_finetuning" if c == "C3" and kind == "main" and rule else "E9",
                              **diff_row(main, other, len(es.q), f"{b}/{set_name}/main-{c}/{key}", strict=rule), "p_raw": es.auroc_perm_p(main_p, c_p, fs, None, key)},
                             {**base, "quantity": "setting_minus_frozen", "family": "E9",
                              **diff_row(other, frozen, len(es.q), f"{b}/{set_name}/{c}-frozen/{key}", strict=rule),
                              "p_raw": es.auroc_perm_p(c_p, [frozen_p], fs, None, key)}]
                if kind == "main":
                    rows += _swap_rows(cfg, es, b, c, ident, missing)
    from inference.tasks import extra_tasks
    task_rows = []
    for b in cfg["training"]["comparison_backbones"]:
        for c, tasks in extra_tasks(cfg).items():
            _task_rows(cfg, b, c, set(tasks), task_rows, missing)
    joint_fdr(rows, task_rows)
    out = tables(cfg)
    write_table(rows, os.path.join(out, "e9_comparisons.csv"), None)
    write_table(task_rows, os.path.join(out, "e9_tasks.csv"), None)
    append_status(status_path(cfg, "training_settings"), f"E9: {len(rows)} rows")
    if missing:
        raise MissingInput(f"{len(missing)} (backbone, set, setting) parts lack their answers, first {missing[0]}; the tables cover the others")


def _swap_rows(cfg: Dict, es: EvalSet, b: str, c: str, ident: Dict, missing: List[str]) -> List[Dict]:
    answers = {k: [swap_answers(es, r, "swap_opp") for r in runs_of(cfg, b, k)] for k in ("main", c)}
    if any(a is None for v in answers.values() for a in v):
        missing.append(f"{b}/{es.set}/{c}/swap_opp")
        return []
    shown, fs, sign = answers["main"][0][1], es.findings(), {1: 1.0, 0: -1.0}

    def masks(f, part):
        return (es.q["finding"].to_numpy() == f) & (shown == part)
    youden = {k: over_seeds([macro_rate(es, lambda f, y=y: y, masks, fs, sign) for y, _ in v]) for k, v in answers.items()}
    if any(v is None for v in youden.values()):
        return []
    diff = np.mean([y for y, _ in answers["main"]], axis=0) - np.mean([y for y, _ in answers[c]], axis=0)
    return [{**ident, "setting": c, "metric": "swap_following", "quantity": "level", **level_row(youden[c], len(es.q), "difference", f"{b}/{es.set}/{c} swap", strict=False)},
            {**ident, "setting": c, "metric": "swap_following", "quantity": "main_minus_setting", "family": "E9",
             **diff_row(youden["main"], youden[c], len(es.q), f"{b}/{es.set}/{c} swap difference", strict=False),
             "p_raw": es.linear_perm_p(diff, rate_weights(es, masks, fs, sign))}]


def _three(rows: List[Dict], base: Dict, m: Dict[str, Metric], n: int, unit: str, tests: Dict[str, Dict], strict: bool) -> None:
    what = "/".join(str(v) for v in base.values())
    rows += [{**base, "quantity": "level", **level_row(m["setting"], n, unit, f"{what}/setting", strict=strict)},
             {**base, "quantity": "main_minus_setting", "family": "E9", **diff_row(m["main"], m["setting"], n, f"{what}/main-setting", strict=strict),
              **tests["main_minus_setting"]},
             {**base, "quantity": "setting_minus_frozen", "family": "E9", **diff_row(m["setting"], m["frozen"], n, f"{what}/setting-frozen", strict=strict),
              **tests["setting_minus_frozen"]}]


def _binary(rows: List[Dict], base: Dict, correct: Dict[str, List[np.ndarray]], mask: np.ndarray, g: GroupedRows, strict: bool = True) -> None:
    m = {k: over_seeds([g.rate(c, mask) for c in v]) for k, v in correct.items()}
    tests = {}
    for name, (a, b) in (("main_minus_setting", ("main", "setting")), ("setting_minus_frozen", ("setting", "frozen"))):
        t = binary_seeds_test(correct[a], correct[b], mask, g.groups)
        tests[name] = {"test": t["test"], "p_raw": t["p_raw"]}
    _three(rows, base, m, int(mask.sum()), "proportion", tests, strict)


def _rates(rows: List[Dict], base: Dict, es: EvalSet, values: Dict[str, List[np.ndarray]], masks, fs: List[str], sign: Dict[int, float], n: int) -> bool:
    m = {k: over_seeds([macro_rate(es, lambda f, x=x: x, masks, fs, sign) for x in v]) for k, v in values.items()}
    if any(v is None for v in m.values()):
        return False
    w = rate_weights(es, masks, fs, sign)
    mean = {k: np.mean(v, axis=0) for k, v in values.items()}
    tests = {"main_minus_setting": {"p_raw": es.linear_perm_p(mean["main"] - mean["setting"], w)},
             "setting_minus_frozen": {"p_raw": es.linear_perm_p(mean["setting"] - mean["frozen"], w)}}
    _three(rows, base, m, n, "difference", tests, False)
    return True


def _set_tasks(cfg: Dict, es: EvalSet, labels: Dict[str, List[str]], tasks: Set[str], ident: Dict, rows: List[Dict], missing: List[str]) -> None:
    fs, ident = es.findings(), {**ident, "set": es.set, "modality": es.modality}
    if {"referral_same", "referral_other"} <= tasks:
        p = {k: referral_p(es, xs) for k, xs in labels.items()}
        if any(v is None for v in p.values()):
            missing.append(f"{ident['backbone']}/{ident['setting']}/{es.set}/referral")
        else:
            masks = negative_masks(es)
            for t in ("same", "other"):
                base = {**ident, "task": "referral", "text": t}
                if not _rates(rows, {**base, "metric": "yes_share_change_negatives"}, es, {k: yes_changes(v, t) for k, v in p.items()}, masks, fs, {0: 1.0},
                              int((es.y == 0).sum())):
                    missing.append(f"{ident['backbone']}/{ident['setting']}/{es.set}/referral: a finding without reference-negative questions")
                for key, metric in METRICS.items():
                    m = {k: over_seeds([es.macro(x, fs, None, key) for x in v[t]]) for k, v in p.items()}
                    tests = {"main_minus_setting": {"p_raw": es.auroc_perm_p(p["main"][t], p["setting"][t], fs, None, key)},
                             "setting_minus_frozen": {"p_raw": es.auroc_perm_p(p["setting"][t], p["frozen"][t], fs, None, key)}}
                    _three(rows, {**base, "metric": metric}, m, len(es.q), "proportion", tests, key == "auroc")
    everything = np.ones(len(es.q), dtype=bool)
    for task in sorted(tasks & {"comprehension_same", "comprehension_other"}):
        hits = {k: [comprehension_hits(cfg, es, x, task, "stems") for x in xs] for k, xs in labels.items()}
        if any(h is None for v in hits.values() for h in v):
            missing.append(f"{ident['backbone']}/{ident['setting']}/{es.set}/{task}")
            continue
        _binary(rows, {**ident, "task": task, "text": "", "metric": "share_naming_suspected_finding"}, hits, everything, es, strict=False)
    if "swap_same" in tasks:
        answers = {k: [swap_answers(es, x, "swap_same") for x in xs] for k, xs in labels.items()}
        if any(a is None for v in answers.values() for a in v):
            missing.append(f"{ident['backbone']}/{ident['setting']}/{es.set}/swap_same")
        else:
            shown = answers["frozen"][0][1]

            def masks(f, part):
                return (es.q["finding"].to_numpy() == f) & (shown == part)
            if not _rates(rows, {**ident, "task": "swap_same", "text": "", "metric": "swap_following"}, es, {k: [y for y, _ in v] for k, v in answers.items()}, masks, fs,
                          {1: 1.0, 0: -1.0}, len(es.q)):
                missing.append(f"{ident['backbone']}/{ident['setting']}/{es.set}/swap_same: a finding without both labels among its replacements")


def _task_rows(cfg: Dict, b: str, c: str, tasks: Set[str], rows: List[Dict], missing: List[str]) -> None:
    labels = {"main": runs_of(cfg, b, "main"), "setting": runs_of(cfg, b, c), "frozen": [b]}
    ident = {"backbone": b, "setting": c}
    if tasks & {"referral_same", "referral_other", "comprehension_same", "comprehension_other", "swap_same"}:
        for set_name in modality_sets(cfg):
            _set_tasks(cfg, EvalSet(cfg, set_name, "main"), labels, tasks, ident, rows, missing)
    if "indications" in tasks:
        _indication_tasks(cfg, labels, ident, rows, missing)
    if "benchmarks" in tasks:
        for name in benchmark_sets(cfg):
            bench = Benchmark(cfg, name)
            answers = {k: [bench.answers(x) for x in xs] for k, xs in labels.items()}
            if any(a is None for v in answers.values() for a in v):
                missing.append(f"{b}/{c}/{name}")
                continue
            try:
                frozen = [bench.frozen_reference(b, benchmark_correct(cfg, answers["frozen"][0]))]
            except MissingInput as e:
                missing.append(f"{b}/{c}/{name}: {e}")
                continue
            correct = {"main": [benchmark_correct(cfg, a) for a in answers["main"]], "setting": [benchmark_correct(cfg, a) for a in answers["setting"]], "frozen": frozen}
            _binary(rows, {**ident, "set": name, "modality": "", "task": "benchmarks", "text": "", "metric": "accuracy"}, correct, np.ones(len(bench.q), dtype=bool), bench.g)
    if "readers" in tasks:
        answers = {k: [reader_answers(cfg, x) for x in xs] for k, xs in labels.items()}
        if any(a is None for v in answers.values() for a in v):
            missing.append(f"{b}/{c}/readers")
        else:
            base = answers["frozen"][0]
            base = base.loc[base.index.isin(reader_kept(cfg))]
            correct = {k: [reader_correct(base, a) for a in v] for k, v in answers.items()}
            _binary(rows, {**ident, "set": "reader_set", "modality": "", "task": "readers", "text": "", "metric": "accuracy"}, correct, np.ones(len(base), dtype=bool),
                    reader_groups(base))


def _indication_tasks(cfg: Dict, labels: Dict[str, List[str]], ident: Dict, rows: List[Dict], missing: List[str]) -> None:
    pairs = {k: [indication_pairs(cfg, x) for x in xs] for k, xs in labels.items()}
    if any(v is None for vs in pairs.values() for v in vs):
        missing.append(f"{ident['backbone']}/{ident['setting']}/indications")
        return
    base = pairs["frozen"][0]
    if any(not v.index.equals(base.index) for vs in pairs.values() for v in vs):
        raise ValueError(f"the indication pairs of {ident['backbone']} and of its runs differ")
    g, blocks = GroupedRows(base["group"].to_numpy()), finding_blocks(cfg)
    taught = base["finding"].map(lambda f: f in blocks and role(blocks[f]) == "taught").to_numpy()
    change = {k: [(v["yes_indication"] - v["yes_none"]).to_numpy() for v in vs] for k, vs in pairs.items()}
    for (lab, name), (scope, in_scope) in ((l, sc) for l in ((1, "positive"), (0, "negative"))
                                           for sc in (("all", np.ones(len(base), dtype=bool)), ("taught", taught), ("untaught", ~taught))):
        mask = base["named"].to_numpy() & (base["label"].to_numpy() == lab) & in_scope
        if not mask.any():
            continue
        m = {k: over_seeds([g.rate(c, mask) for c in v]) for k, v in change.items()}
        w = np.where(mask, 1.0 / mask.sum(), 0.0)
        mean = {k: np.mean(v, axis=0) for k, v in change.items()}
        tests = {"main_minus_setting": {"p_raw": g.linear_perm_p(mean["main"] - mean["setting"], w)},
                 "setting_minus_frozen": {"p_raw": g.linear_perm_p(mean["setting"] - mean["frozen"], w)}}
        base_row = {**ident, "set": "mimic", "modality": "cxr", "task": "indications", "text": f"{name} pairs, {scope} findings", "metric": "yes_share_change_indication"}
        _three(rows, base_row, m, int(mask.sum()), "difference", tests, False)
