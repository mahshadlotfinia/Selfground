"""
training/runs.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Dict, List, Tuple


PROJECT = "Selfground"


def setting_spec(cfg: Dict, setting: str) -> Dict:
    t = cfg["training"]
    spec = {"setting": setting, "variant": "main", "teacher": "fused", "items": "self", "keep": True, "text": True, "lr": float(t["lr"]), "evidence": False,
            "objective": "selfground"}
    changes = {"main": {}, "C3": {"teacher": "none", "items": "labeled"},
               "C7": {"teacher": "head"}, "C8": {"evidence": "fp32"}, "C9a": {"text": False}, "C9b": {"keep": False}, "C10": {"teacher": "permuted"}}
    e11 = {name: {"variant": str(variant), "lr": float(lr)} for name, variant, lr in t["e11"]}
    if setting in changes:
        return {**spec, **changes[setting]}
    if setting in e11:
        return {**spec, **e11[setting]}
    raise KeyError(f"no training setting {setting!r}")


def enumerate_runs(cfg: Dict) -> List[Tuple[str, str, str, int]]:
    t, seeds = cfg["training"], [int(s) for s in cfg["dev"]["seeds"]]
    plan = [(b, "main") for b in cfg["backbones"]]
    plan += [(b, c) for b in t["comparison_backbones"] for c in t["comparisons"]]
    plan += [(str(cfg["dev"]["e11_backbone"]), name) for name, _, _ in t["e11"]]
    runs = [(f"{b}__{s}__seed{k}", b, s, k) for b, s in plan for k in seeds]
    if len(runs) != int(t["n_runs"]):
        raise ValueError(f"the settings give {len(runs)} runs, while training.n_runs says {t['n_runs']}")
    unknown = [b for b, _ in plan if b not in cfg["backbones"]]
    if unknown:
        raise ValueError(f"training settings name models that are not backbones: {sorted(set(unknown))}")
    for _, s in plan:
        setting_spec(cfg, s)
    return runs


def run_dir(cfg: Dict, run_id: str) -> str:
    return os.path.join(cfg["outputs"]["runs_dir"], run_id)


def parse_run(cfg: Dict, run_id: str) -> Tuple[str, str, int]:
    for rid, b, s, k in enumerate_runs(cfg):
        if rid == run_id:
            return b, s, k
    raise KeyError(f"{run_id} is not a run of the enumeration")
