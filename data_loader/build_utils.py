"""
data_loader/build_utils.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import os
from typing import Dict

import numpy as np
import pandas as pd

from Inference.resume_utils import digest_file


def read_csv_defensively(path: str, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", low_memory=False, **kwargs)


def file_signature(path: str, digest_max_bytes: int = 64 * 1024 ** 2) -> Dict:
    if not os.path.isfile(path):
        return {"size": None, "digest": None}
    size = int(os.path.getsize(path))
    return {"size": size} if size > digest_max_bytes else {"size": size, "digest": digest_file(path)}


def tree_signature(path: str) -> Dict:
    if not os.path.isdir(path):
        return {"n_files": None, "names": None}
    names = []
    for root, dirs, files in os.walk(path):
        dirs.sort()
        rel = os.path.relpath(root, path)
        names.extend(os.path.normpath(os.path.join(rel, f)) for f in sorted(files))
    return {"n_files": len(names), "names": hashlib.blake2b("\n".join(names).encode("utf-8"), digest_size=16).hexdigest()}


def cap_keys(frame: pd.DataFrame) -> np.ndarray:
    return frame["cap_id" if "cap_id" in frame.columns else "group_id"].to_numpy()


def capped_count(groups: np.ndarray, cap: int) -> int:
    if len(groups) == 0:
        return 0
    _, counts = np.unique(np.asarray(groups), return_counts=True)
    return int(np.minimum(counts, cap).sum())


def draw_capped(frame: pd.DataFrame, n: int, cap: int, rng: np.random.Generator) -> pd.DataFrame:
    groups = cap_keys(frame)
    taken, used = [], {}
    for i in rng.permutation(len(frame)):
        g = groups[i]
        if used.get(g, 0) >= cap:
            continue
        used[g] = used.get(g, 0) + 1
        taken.append(int(i))
        if len(taken) == n:
            break
    if len(taken) < n:
        raise ValueError(f"only {len(taken)} rows are available within {cap} per group, and {n} were asked for")
    return frame.iloc[sorted(taken)]


def mask_is_empty(path: str) -> bool:
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("L").getbbox() is None
