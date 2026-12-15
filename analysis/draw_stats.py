"""
analysis/draw_stats.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from data_loader.sets import findings
from heads.draws import evaluated, read_draws
from heads.fuse import fused_npz
from Inference.report_utils import metric_from_replicates


def modality_findings(cfg: Dict) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for m, f, _ in findings(cfg):
        out.setdefault(m, []).append(f)
    return out


def evaluated_findings(cfg: Dict, set_name: str, candidates: Sequence[str], n: int) -> List[str]:
    return [f for f in candidates if evaluated(read_draws(cfg, set_name, f), n)]


class FusedArrays:

    def __init__(self, cfg: Dict):
        self.cfg, self._cache = cfg, {}

    def arrays(self, model: str, set_name: str) -> Optional[Dict[str, np.ndarray]]:
        key = (model, set_name)
        if key not in self._cache:
            path = fused_npz(self.cfg, model, set_name)
            if os.path.exists(path):
                with np.load(path, allow_pickle=False) as z:
                    self._cache[key] = {k: z[k] for k in z.files if not k.split("__")[-1].startswith("_bp_")}
            else:
                self._cache[key] = None
        return self._cache[key]

    def get(self, model: str, set_name: str, finding: str, kind: str, name: str, n: int) -> Optional[np.ndarray]:
        a = self.arrays(model, set_name)
        return None if a is None else a.get(f"{finding}__{kind}__{name}_{n}")

    def macro(self, model: str, set_name: str, fs: Sequence[str], name: str, n: int, kind: str = "own") -> Optional[np.ndarray]:
        parts = [self.get(model, set_name, f, kind, name, n) for f in fs]
        if not fs or any(p is None for p in parts):
            return None
        return np.mean(np.vstack(parts).astype(np.float64), axis=0)


def draw_summary(values: np.ndarray, unit: str, what: str) -> Dict:
    v = np.asarray(values, dtype=np.float64)
    finite = v[np.isfinite(v)]
    row = metric_from_replicates(v, int(finite.size), unit, what, strict=False)
    row.update(p5_raw=float(np.percentile(finite, 5)) if finite.size else np.nan, share_above_zero=float(np.mean(finite > 0)) if finite.size else np.nan,
               n_draws_undefined=int(v.size - finite.size))
    return row
