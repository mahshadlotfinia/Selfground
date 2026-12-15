"""
data_loader/indication_cases.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
import re
from typing import Dict

import numpy as np
import pandas as pd

from Inference.resume_utils import MissingInput


INDICATION_HEADER_RE = re.compile(r'\b(INDICATION|HISTORY|CLINICAL HISTORY|REASON FOR (?:EXAM|STUDY|EXAMINATION))\s*:\s*', re.IGNORECASE)
NEXT_HEADER_RE = re.compile(r'\n\s*[A-Z][A-Z /]{2,40}:\s')


def read_text_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    except OSError:
        return ""


def indication_runs_to_end(report_text: str) -> bool:
    m = INDICATION_HEADER_RE.search(report_text or "")
    return bool(m) and NEXT_HEADER_RE.search(report_text[m.end():]) is None


def indication_spans_paragraphs(report_text: str) -> bool:
    m = INDICATION_HEADER_RE.search(report_text or "")
    if not m:
        return False
    rest = report_text[m.end():]
    nxt = NEXT_HEADER_RE.search(rest)
    section = rest[:nxt.start()] if nxt else rest
    return re.search(r"\n\s*\n", section.strip()) is not None


def analyzed_indication_cases(cfg: Dict) -> pd.DataFrame:
    a = cfg["answers"]
    cases = pd.read_csv(cfg["inputs"]["indication_case_set"], low_memory=False, keep_default_na=False, dtype=str)
    cases = cases[cases["indication_text"].str.strip().str.len() >= int(a["min_indication_chars"])].reset_index(drop=True)
    keep = []
    for case_id, rel in zip(cases["case_id"], cases["report_rel_path"]):
        text = read_text_file(os.path.join(a["mimic_root"], rel))
        if not text.strip():
            raise MissingInput(f"the report of indication case {case_id} is absent or empty: {rel}")
        keep.append(not (indication_runs_to_end(text) or indication_spans_paragraphs(text)))
    return cases[np.asarray(keep, dtype=bool)].reset_index(drop=True)
