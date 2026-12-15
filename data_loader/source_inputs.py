"""
data_loader/source_inputs.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data_loader.sets import findings, modality_sets
from Inference.resume_utils import GateFailure, MissingInput, append_status, read_jsonl, single_shot_line, status_path, write_csv_if_changed


PROJECT = "Selfground"
INPUTS_VERSION = 2
MANIFEST_COLUMNS = ("question_id", "modality", "finding", "dataset", "case_id", "group_id", "partition", "label", "image_path", "input_size")
PARTITION_COLUMNS = ("case_id", "dataset", "key", "group_id", "split", "partition", "image_path")
ID_COLUMNS = {c: str for c in ("question_id", "modality", "finding", "dataset", "case_id", "key", "group_id", "split", "partition", "image_path")}


def _cfg(cfg_path: str) -> Dict:
    from config.serde import read_config
    return read_config(cfg_path)[PROJECT]


def manifest_csv(cfg: Dict, set_name: str) -> str:
    return os.path.join(cfg["sources"]["question_sets_dir"], f"manifest_{set_name}.csv")


def partition_csv(cfg: Dict, dataset: str) -> str:
    return os.path.join(cfg["sources"]["partitions_dir"], f"{dataset}.csv")


def run_jsonl(cfg: Dict, set_name: str, model: str, condition: str) -> str:
    return os.path.join(cfg["sources"]["runs_dir"], set_name, model, f"{condition}.jsonl")


def external_sets(cfg: Dict) -> List[str]:
    return [str(s) for s, _ in cfg["inputs"]["external_questions"]]


def benchmark_sets(cfg: Dict) -> List[str]:
    return [str(s) for s, _ in cfg["inputs"]["benchmark_questions"]]


def read_manifest(cfg: Dict, set_name: str, usecols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    path = manifest_csv(cfg, set_name)
    if not os.path.exists(path):
        raise MissingInput(f"the question set {set_name} is absent: {path}")
    return pd.read_csv(path, low_memory=False, usecols=usecols, keep_default_na=False,
                       dtype={k: v for k, v in ID_COLUMNS.items() if usecols is None or k in usecols})


def read_partition(cfg: Dict, dataset: str) -> pd.DataFrame:
    path = partition_csv(cfg, dataset)
    if not os.path.exists(path):
        raise MissingInput(f"the partition of {dataset} is absent: {path}")
    return pd.read_csv(path, low_memory=False, keep_default_na=False, dtype={k: str for k in PARTITION_COLUMNS})


def read_answers(cfg: Dict, set_name: str, model: str, condition: str, question_ids: Sequence[str]) -> pd.DataFrame:
    path = run_jsonl(cfg, set_name, model, condition)
    if not os.path.exists(path):
        raise MissingInput(f"{model} has no saved {condition} answers for {set_name}: {path}")
    newest: Dict[str, Dict] = {}
    for rec in read_jsonl(path, owner="source_inputs"):
        qid = rec.get("question_id")
        if qid is not None and int(rec.get("repeat") or 0) == 0:
            newest[str(qid)] = rec
    rows = []
    for qid in question_ids:
        rec = newest.get(str(qid), {})
        p, parsed = rec.get("p_yes"), rec.get("parsed_answer")
        rows.append({"question_id": str(qid), "has_record": bool(rec), "p_yes": float(p) if p is not None else np.nan,
                     "parsed_answer": int(parsed) if parsed is not None else np.nan, "finding": rec.get("finding"), "label": rec.get("label"),
                     "input_key": rec.get("input_key") or ""})
    return pd.DataFrame(rows)


def served_image_tokens(cfg: Dict, set_name: str, model: str) -> float:
    paths = {c: run_jsonl(cfg, set_name, model, c) for c in ("original", "no_image")}
    absent = [p for p in paths.values() if not os.path.exists(p)]
    if absent:
        raise MissingInput(f"{model} has no saved records to count its image tokens on {set_name}: {absent[0]}")
    bare: Dict[str, List[int]] = {}
    for rec in read_jsonl(paths["no_image"], owner="source_inputs"):
        if rec.get("prompt_tokens") is not None:
            bare.setdefault(str(rec.get("finding")), []).append(int(rec["prompt_tokens"]))
    diffs = [int(rec["prompt_tokens"]) - float(np.median(bare[str(rec.get("finding"))])) for rec in read_jsonl(paths["original"], owner="source_inputs")
             if rec.get("prompt_tokens") is not None and str(rec.get("finding")) in bare]
    if not diffs:
        raise MissingInput(f"the saved records of {model} on {set_name} carry no prompt token counts")
    return float(np.median(diffs))


def _row(item: str, kind: str, expected, found, ok: bool, missing: bool = False, detail: str = "") -> Dict:
    return {"item": item, "kind": kind, "expected": str(expected), "found": str(found),
            "status": "missing" if missing else ("ok" if ok else "mismatch"), "detail": detail}


def _check_main_set(cfg: Dict, set_name: str, expected: Dict[str, int]) -> Tuple[List[Dict], Optional[pd.DataFrame]]:
    rows: List[Dict] = []
    path = manifest_csv(cfg, set_name)
    if not os.path.exists(path):
        return [_row(f"manifest {set_name}", "question set", sum(expected.values()), "absent", False, missing=True, detail=path)], None
    q = read_manifest(cfg, set_name)
    absent = [c for c in MANIFEST_COLUMNS if c not in q.columns]
    rows.append(_row(f"manifest {set_name} columns", "question set", "all required", "missing " + ", ".join(absent) if absent else "all", not absent))
    rows.append(_row(f"manifest {set_name} unique question ids", "question set", len(q), q["question_id"].nunique(), q["question_id"].is_unique))
    for finding, n in expected.items():
        sub = q[q["finding"] == finding]
        pos = int((sub["label"].astype(int) == 1).sum()) if len(sub) else 0
        rows.append(_row(f"{set_name}/{finding} questions", "question set", n, len(sub), len(sub) == n))
        rows.append(_row(f"{set_name}/{finding} positives", "question set", len(sub) // 2, pos, len(sub) > 0 and 2 * pos == len(sub)))
    extra = sorted(set(q["finding"]) - set(expected))
    rows.append(_row(f"manifest {set_name} findings", "question set", len(expected), q["finding"].nunique(), not extra, detail=", ".join(extra)))
    empty = int((q["image_path"].astype(str).str.strip() == "").sum() + (q["group_id"].astype(str).str.strip() == "").sum())
    rows.append(_row(f"manifest {set_name} image paths and groups", "question set", 0, empty, empty == 0))
    sizes = sorted(set(q["input_size"].astype(int)))
    rows.append(_row(f"manifest {set_name} input size", "question set", "one size", sizes, len(sizes) == 1))
    return rows, q


def _check_counted_set(cfg: Dict, set_name: str, n: int, kind: str) -> Tuple[List[Dict], Optional[pd.DataFrame]]:
    path = manifest_csv(cfg, set_name)
    if not os.path.exists(path):
        return [_row(f"manifest {set_name}", kind, n, "absent", False, missing=True, detail=path)], None
    q = read_manifest(cfg, set_name)
    return [_row(f"manifest {set_name} questions", kind, n, len(q), len(q) == n),
            _row(f"manifest {set_name} unique question ids", kind, len(q), q["question_id"].nunique(), q["question_id"].is_unique)], q


def _check_answers(cfg: Dict, set_name: str, q: pd.DataFrame, models: List[str]) -> Tuple[List[Dict], List[Dict]]:
    rows, coverage = [], []
    qids = q["question_id"].tolist()
    want_finding = dict(zip(q["question_id"], q["finding"].astype(str)))
    want_label = dict(zip(q["question_id"], q["label"].astype(int)))
    want_case = dict(zip(q["question_id"], q["case_id"].astype(str)))
    for model in models:
        path = run_jsonl(cfg, set_name, model, "original")
        if not os.path.exists(path):
            rows.append(_row(f"answers {model}/{set_name}", "saved answers", len(qids), "absent", False, missing=True, detail=path))
            continue
        a = read_answers(cfg, set_name, model, "original", qids)
        keys = a["input_key"].astype(str).str.split("|")
        n_key = int(sum(1 for qid, k in zip(a["question_id"], keys) if len(k) < 2 or k[0] != "original" or k[1] != want_case[qid]))
        n_finding = int(sum(1 for qid, f, h in zip(a["question_id"], a["finding"], a["has_record"]) if h and str(f) != want_finding[qid]))
        n_label = int(sum(1 for qid, lab, h in zip(a["question_id"], a["label"], a["has_record"])
                          if h and (lab is None or int(lab) != want_label[qid])))
        n_rec, n_finite = int(a["has_record"].sum()), int(np.isfinite(a["p_yes"].to_numpy(dtype=float)).sum())
        cov = {"set": set_name, "model": model, "n_questions": len(qids), "n_records": n_rec, "n_finite": n_finite,
               "n_finding_mismatch": n_finding, "n_label_mismatch": n_label, "n_input_key_mismatch": n_key}
        coverage.append(cov)
        ok = n_rec == n_finite == len(qids) and n_finding == n_label == n_key == 0
        rows.append(_row(f"answers {model}/{set_name}", "saved answers", len(qids), n_finite, ok,
                         detail="" if ok else f"{n_rec} records, {n_finding} finding and {n_label} label mismatches, {n_key} input keys of another image"))
    return rows, coverage


def check_inputs(cfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    from tqdm import tqdm
    from models.panel import panel
    models = [m["name"] for m in panel(cfg)]
    rows, coverage, datasets = [], [], set()
    expected_main: Dict[str, Dict[str, int]] = {}
    for set_name, finding, n in cfg["inputs"]["main_questions"]:
        expected_main.setdefault(str(set_name), {})[str(finding)] = int(n)
    declared = {(m, f) for m, f, _ in findings(cfg)}
    expected = {(s, f) for s, fs in expected_main.items() for f in fs}
    rows.append(_row("findings of question_sets and of inputs.main_questions", "config", len(declared), len(expected), declared == expected,
                     detail=", ".join(f"{s}/{f}" for s, f in sorted(declared ^ expected))))
    sets = [(s, "question set") for s in expected_main] + [(s, "external set") for s in external_sets(cfg)]
    counts = {str(s): int(n) for s, n in cfg["inputs"]["external_questions"]}
    for set_name, kind in tqdm(sets, desc="[inputs] question sets and saved answers", unit="set"):
        if kind == "question set":
            r, q = _check_main_set(cfg, set_name, expected_main[set_name])
        else:
            r, q = _check_counted_set(cfg, set_name, counts[set_name], kind)
        rows += r
        if q is None:
            continue
        datasets |= set(q["dataset"].astype(str))
        r, c = _check_answers(cfg, set_name, q, models)
        rows += r
        coverage += c
    for set_name, n in cfg["inputs"]["benchmark_questions"]:
        rows += _check_counted_set(cfg, str(set_name), int(n), "benchmark")[0]
    dev = {str(d): int(n) for d, n in cfg["inputs"]["dev_images"]}
    for dataset in sorted(datasets | set(dev)):
        path = partition_csv(cfg, dataset)
        if not os.path.exists(path):
            rows.append(_row(f"partition {dataset}", "partition", "present", "absent", False, missing=True, detail=path))
            continue
        part = read_partition(cfg, dataset)
        absent = [c for c in PARTITION_COLUMNS if c not in part.columns]
        rows.append(_row(f"partition {dataset} columns", "partition", "all required", "missing " + ", ".join(absent) if absent else "all", not absent))
        if dataset in dev and not absent:
            n_dev = int((part["partition"] == "dev").sum())
            rows.append(_row(f"partition {dataset} development images", "partition", dev[dataset], n_dev, n_dev == dev[dataset]))
    inp = cfg["inputs"]
    case_set = inp["indication_case_set"]
    if os.path.exists(case_set):
        g = pd.read_csv(case_set, low_memory=False, usecols=["case_id", "indication_text"], dtype=str, keep_default_na=False)
        n_ind = int((g["indication_text"].str.strip() != "").sum())
        rows.append(_row("indication case set cases", "case set", int(inp["indication_cases"]), len(g), len(g) == int(inp["indication_cases"])))
        rows.append(_row("indication case set indications", "case set", int(inp["indication_texts"]), n_ind, n_ind == int(inp["indication_texts"])))
    else:
        rows.append(_row("indication case set", "case set", "present", "absent", False, missing=True, detail=case_set))
    reader = inp["reader_cases_csv"]
    if os.path.exists(reader):
        r = pd.read_csv(reader, low_memory=False, usecols=["case_id"], dtype=str, keep_default_na=False)
        rows.append(_row("reader set cases", "case set", int(inp["reader_cases"]), r["case_id"].nunique(),
                         len(r) == r["case_id"].nunique() == int(inp["reader_cases"])))
    else:
        rows.append(_row("reader set", "case set", "present", "absent", False, missing=True, detail=reader))
    rows += _case_set_files(cfg)
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def _case_set_files(cfg: Dict) -> List[Dict]:
    from Inference.tasks import mimic_path
    inp, rows = cfg["inputs"], []
    lists = []
    if os.path.exists(inp["indication_case_set"]):
        g = pd.read_csv(inp["indication_case_set"], low_memory=False, usecols=["image_key", "report_rel_path", "indication_text"], dtype=str, keep_default_na=False)
        lists.append(("MIMIC-CXR images of the indication case set", [mimic_path(cfg, k) for k in g["image_key"]]))
        named = g[g["indication_text"].str.strip().str.len() >= int(cfg["answers"]["min_indication_chars"])]
        lists.append(("MIMIC-CXR reports of the cases with an indication", [os.path.join(cfg["answers"]["mimic_root"], p) for p in named["report_rel_path"]]))
    if os.path.exists(inp["reader_cases_csv"]):
        r = pd.read_csv(inp["reader_cases_csv"], low_memory=False, usecols=["image_path"], dtype=str, keep_default_na=False)
        lists.append(("MIMIC-CXR images of the reader set", [mimic_path(cfg, p) for p in r["image_path"]]))
    for item, paths in lists:
        absent = [p for p in paths if not os.path.exists(p)]
        rows.append(_row(item, "case set files", len(paths), len(paths) - len(absent), not absent, missing=bool(absent), detail=absent[0] if absent else ""))
    return rows


def _input_files(cfg: Dict) -> List[str]:
    from models.panel import panel
    files = [manifest_csv(cfg, s) for s in modality_sets(cfg) + external_sets(cfg) + benchmark_sets(cfg)]
    part_dir = cfg["sources"]["partitions_dir"]
    if os.path.isdir(part_dir):
        files += sorted(os.path.join(part_dir, f) for f in os.listdir(part_dir) if f.endswith(".csv"))
    files += [run_jsonl(cfg, s, m["name"], "original") for s in modality_sets(cfg) + external_sets(cfg) for m in panel(cfg)]
    files += [cfg["inputs"]["indication_case_set"], cfg["inputs"]["reader_cases_csv"]]
    return files


@single_shot_line("check_inputs", _input_files, version=INPUTS_VERSION)
def main_check_inputs(cfg_path: str) -> None:
    cfg = _cfg(cfg_path)
    status = status_path(cfg, "check_inputs")
    append_status(status, "start")
    checks, coverage = check_inputs(cfg)
    out_dir = cfg["outputs"]["inputs_dir"]
    write_csv_if_changed(checks, os.path.join(out_dir, "inputs_check.csv"))
    write_csv_if_changed(coverage, os.path.join(out_dir, "answers_coverage.csv"))
    n = checks["status"].value_counts().to_dict()
    append_status(status, f"done: {n}")
    missing = checks[checks["status"] == "missing"]
    if len(missing):
        raise MissingInput(f"{len(missing)} input(s) are absent, first: {missing['item'].iloc[0]} ({missing['detail'].iloc[0]})")
    bad = checks[checks["status"] == "mismatch"]
    if len(bad):
        raise GateFailure(f"{len(bad)} input check(s) disagree with the configuration, first: {bad['item'].iloc[0]} "
                          f"(expected {bad['expected'].iloc[0]}, found {bad['found'].iloc[0]}; {bad['detail'].iloc[0]})")
