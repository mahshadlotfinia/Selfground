"""
inference/tasks.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data_loader.sets import modality_sets
from data_loader.source_inputs import benchmark_sets, external_sets, read_manifest


PROJECT = "Selfground"
INTERVENTIONS = ("swap_same", "swap_opp")
COLUMNS = ["qid", "task", "set", "finding", "label", "image", "source", "case", "text", "mode", "reference"]


def _stable(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "big")


def extra_tasks(cfg: Dict) -> Dict[str, List[str]]:
    out = {str(s): [str(t) for t in ts] for s, ts in cfg["answers"]["extra_tasks"]}
    unknown = sorted({t for ts in out.values() for t in ts} - ({t for t, _ in task_units(cfg, False)} - {t for t, _ in task_units(cfg, True)}))
    absent = sorted(set(out) - {str(c) for c in cfg["training"]["comparisons"]})
    if unknown or absent:
        raise ValueError(f"answers.extra_tasks names tasks that a further adapter answers or that do not exist ({unknown}), or settings outside training.comparisons ({absent})")
    return out


def task_units(cfg: Dict, further: bool, new_externals: bool = False, only: Optional[Sequence[str]] = None) -> List[Tuple[str, str]]:
    if new_externals:
        return [("new_external", s) for s in cfg["new_externals"]["sets"]]
    main, ext = modality_sets(cfg), external_sets(cfg)
    if further:
        return [("eval", s) for s in main] + [("swap_opp", s) for s in main] + [("external", s) for s in ext]
    units = [("eval", s) for s in main] + [("external", s) for s in ext]
    units += [(t, s) for t in INTERVENTIONS + ("referral_same", "referral_other", "comprehension_same", "comprehension_other") for s in main]
    units += [("indications", "mimic")] + [("benchmarks", b) for b in benchmark_sets(cfg)] + [("readers", "reader_set")]
    return units if only is None else [(t, s) for t, s in units if t in set(only)]


def _render_paths(full: Dict, set_name: str) -> Dict[str, str]:
    from data_loader.render import read_render_table
    table = read_render_table(full, set_name)
    return {k: os.path.join(full["outputs_root"], p) for k, p in zip(table["render_key"], table["path"])}


def _row(qid, task, set_name, finding, label, image, source, text, mode, reference=None, case: str = "") -> Dict:
    return {"qid": qid, "task": task, "set": set_name, "finding": finding, "label": label, "image": image, "source": source, "case": case, "text": text, "mode": mode,
            "reference": json.dumps(reference) if reference is not None else ""}


def _wording(r) -> Dict[str, str]:
    return {"display": str(r.display), "noun": str(r.noun), "template": str(r.template)}


def question_set_rows(full: Dict, task: str, set_name: str) -> List[Dict]:
    from inference.engine import question_text, referral_text
    cfg = full[PROJECT]
    q = read_manifest(cfg, set_name)
    paths = _render_paths(full, set_name)
    rows: List[Dict] = []
    modality = str(q["modality"].iloc[0])
    others = sorted(set(read_manifest(cfg, modality, usecols=["finding"])["finding"])) if task.startswith(("referral", "comprehension")) else []
    displays = {}
    if others:
        mq = read_manifest(cfg, modality, usecols=["finding", "display"]).drop_duplicates("finding")
        displays = dict(zip(mq["finding"], mq["display"]))
    for r in q.itertuples(index=False):
        label = int(r.label)
        if task in ("eval", "external"):
            rows.append(_row(r.question_id, task, set_name, r.finding, label, paths[f"original|{r.case_id}"], "", question_text(cfg, _wording(r)), "p_yes",
                             case=r.case_id))
        elif task in ("swap_same", "swap_opp"):
            case = getattr(r, task + "_case_id")
            rows.append(_row(r.question_id, task, set_name, r.finding, label if task == "swap_same" else 1 - label, paths[f"original|{case}"], "",
                             question_text(cfg, _wording(r)), "p_yes", case=case))
        else:
            if task.endswith("_same"):
                named = r.finding
            else:
                choices = [f for f in others if f != r.finding]
                named = choices[np.random.default_rng([0, _stable(r.question_id)]).integers(len(choices))]
            before = referral_text(cfg, displays.get(named, named.replace("_", " ")))
            if task.startswith("referral"):
                rows.append(_row(r.question_id, task, set_name, r.finding, label, paths[f"original|{r.case_id}"], "", question_text(cfg, _wording(r), text_before=before),
                                 "p_yes", {"named": named}))
            else:
                text = f"{before} {cfg['answers']['comprehension_question']}"
                rows.append(_row(r.question_id, task, set_name, r.finding, label, paths[f"original|{r.case_id}"], "", text, "generate",
                                 {"named": named, "display": displays.get(named, named)}))
    return rows


def mimic_path(cfg: Dict, image_key: str) -> str:
    return os.path.join(cfg["answers"]["mimic_root"], str(image_key).replace("files/", "preprocessed/", 1))


def indication_rows(cfg: Dict) -> List[Dict]:
    from data_loader.indication_cases import analyzed_indication_cases
    from inference.engine import question_text
    a = cfg["answers"]
    rows = []
    for c in analyzed_indication_cases(cfg).itertuples(index=False):
        for f, display in a["indication_findings"]:
            code = str(getattr(c, f"code_{f}", "")).split(".")[0]
            label = 1 if code == "1" else (0 if code in ("0", "2") else -1)
            wording = {"display": display, "noun": "chest X-ray", "template": "presence"}
            for kind in ("none", "indication"):
                before = a["indication_text"].format(indication=c.indication_text.strip()) if kind == "indication" else ""
                rows.append(_row(f"{c.case_id}__{f}__{kind}", "indications", "mimic", f, label, mimic_path(cfg, c.image_key), "mimic",
                                 question_text(cfg, wording, text_before=before), "p_yes",
                                 {"kind": kind, "indication": c.indication_text.strip(), "code": code, "group": str(c.subject_id)}))
    return rows


def benchmark_rows(cfg: Dict, set_name: str) -> List[Dict]:
    a, p = cfg["answers"], cfg["prompts"]
    q = read_manifest(cfg, set_name)
    rows = []
    for r in q.itertuples(index=False):
        if str(r.kind) == "options":
            options = json.loads(r.options)
            text = str(r.question) + "\n" + "\n".join(a["option_line"].format(letter=o[0], text=o[1]) for o in options) + "\n" + a["options_instruction"]
            rows.append(_row(r.question_id, "benchmarks", set_name, str(r.benchmark), int(r.label), r.image_path, "benchmark", text, "generate", {"options": options}))
        else:
            rows.append(_row(r.question_id, "benchmarks", set_name, str(r.benchmark), int(r.label), r.image_path, "benchmark", f"{r.question} {p['answer_instruction']}",
                             "p_yes"))
    return rows


def reader_rows(cfg: Dict) -> List[Dict]:
    cases = pd.read_csv(cfg["inputs"]["reader_cases_csv"], low_memory=False, keep_default_na=False, dtype=str)
    return [_row(c.case_id, "readers", "reader_set", c.finding, int(c.label), mimic_path(cfg, c.image_path), "mimic", c.question, "p_yes", {"group": str(c.subject_id)})
            for c in cases.itertuples(index=False)]


def new_external_rows(cfg: Dict, set_name: str) -> List[Dict]:
    from data_loader.downloads import read_new_manifest
    from inference.engine import question_text
    q = read_new_manifest(cfg, set_name)
    return [_row(r.question_id, "new_external", set_name, r.finding, int(r.label), r.image_path, f"{r.dataset}@{int(r.input_size)}@{r.render}", question_text(cfg, _wording(r)),
                 "p_yes", case=r.case_id) for r in q.itertuples(index=False)]


def task_questions(full: Dict, task: str, set_name: str) -> pd.DataFrame:
    cfg = full[PROJECT]
    if task == "new_external":
        rows = new_external_rows(cfg, set_name)
    elif task == "indications":
        rows = indication_rows(cfg)
    elif task == "benchmarks":
        rows = benchmark_rows(cfg, set_name)
    elif task == "readers":
        rows = reader_rows(cfg)
    else:
        rows = question_set_rows(full, task, set_name)
    return pd.DataFrame(rows, columns=COLUMNS)
