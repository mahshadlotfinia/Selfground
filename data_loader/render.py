"""
data_loader/render.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from data_loader.sets import modality_sets
from data_loader.slices import is_slice_path, load_slice
from data_loader.source_inputs import external_sets, manifest_csv, read_manifest, run_jsonl
from Inference.resume_utils import (ClaimedElsewhere, GateFailure, MissingInput, append_status, digest_file, read_build_params,
                                    read_jsonl, run_units_resumable, status_path, write_build_params, write_csv_if_changed)


PROJECT = "Selfground"
RENDER_VERSION = 1
GROUP = "render"
_H5: Dict[str, object] = {}


def pixel_digest(arr: np.ndarray) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(str(arr.shape).encode("ascii"))
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def load_source(image_path: str, root: str) -> np.ndarray:
    from PIL import Image
    if is_slice_path(image_path):
        return load_slice(image_path, root)
    if ".parquet#" in image_path:
        import io
        path, row = image_path.rsplit("#", 1)
        with Image.open(io.BytesIO(parquet_image(os.path.join(root, path), int(row)))) as im:
            return np.asarray(im.convert("RGB"))
    if "#" in image_path:
        import h5py
        path, idx = image_path.rsplit("#", 1)
        full = os.path.join(root, path)
        if full not in _H5:
            _H5[full] = h5py.File(full, "r")
        return np.asarray(_H5[full]["x"][int(idx)], dtype=np.uint8)
    with Image.open(os.path.join(root, image_path)) as im:
        return np.asarray(im.convert("RGB"))


_PARQUET: Dict[str, list] = {}


def parquet_image(path: str, row: int) -> bytes:
    if path not in _PARQUET:
        import pyarrow.parquet as pq
        _PARQUET[path] = pq.read_table(path, columns=["image"]).column("image").to_pylist()
    cell = _PARQUET[path][int(row)]
    return cell["bytes"] if isinstance(cell, dict) else bytes(cell)


def benchmark_input(arr: np.ndarray, max_side: int) -> np.ndarray:
    from PIL import Image
    h, w = arr.shape[:2]
    if max(h, w) <= max_side:
        return arr
    scale = max_side / float(max(h, w))
    return np.asarray(Image.fromarray(arr).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS))


def to_input(arr: np.ndarray, mode: str, size: int) -> np.ndarray:
    from PIL import Image
    img = Image.fromarray(arr)
    if mode == "pad":
        w, h = img.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side))
        canvas.paste(img.convert("RGB"), ((side - w) // 2, (side - h) // 2))
        img = canvas
    elif mode not in ("direct", "direct_bicubic"):
        raise ValueError(f"unknown render mode {mode!r}")
    resample = Image.Resampling.BICUBIC if mode == "direct_bicubic" else Image.Resampling.LANCZOS
    if img.size != (size, size):
        img = img.resize((size, size), resample)
    return np.asarray(img.convert("RGB"))


def render_image(full: Dict, image_path: str, dataset: str, size: int) -> np.ndarray:
    mode = dict(full[PROJECT]["render"]["modes"])[dataset]
    return to_input(load_source(image_path, full["datasets_root"]), mode, size)


def save_png(arr: np.ndarray, path: str) -> None:
    import uuid
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.png"
    try:
        Image.fromarray(arr).save(tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def render_table_csv(cfg: Dict, set_name: str) -> str:
    return os.path.join(cfg["outputs"]["renders_dir"], f"render_table_{set_name}.csv")


def render_sets(cfg: Dict) -> List[str]:
    return modality_sets(cfg) + external_sets(cfg)


def _expected_digests(cfg: Dict, set_name: str, main: bool) -> Dict[str, set]:
    model = str(cfg["render"]["reference_model"])
    out: Dict[str, set] = {}
    for condition in ("original", "swap_same", "swap_opp"):
        path = run_jsonl(cfg, set_name, model, condition)
        if not os.path.exists(path):
            if condition == "original" or main:
                raise MissingInput(f"the saved {condition} records of {model} for {set_name} are absent: {path}")
            continue
        for rec in read_jsonl(path, owner=GROUP):
            parts = str(rec.get("input_key") or "").split("|")
            if len(parts) == 3:
                out.setdefault(f"{parts[0]}|{parts[1]}", set()).add(parts[2])
    return out


class _QuestionRenderer:

    def __init__(self, full: Dict, set_name: str):
        self.full, self.cfg = full, full[PROJECT]
        self.set_name, self.main = set_name, set_name in modality_sets(self.cfg)
        self.manifest = read_manifest(self.cfg, set_name)
        self.size = int(self.manifest["input_size"].iloc[0])
        self.dir = os.path.join(self.cfg["outputs"]["renders_dir"], set_name)
        frames = [self.manifest[["case_id", "image_path", "dataset"]]]
        if self.main:
            frames += [self.manifest[[f"swap_{k}_case_id", f"swap_{k}_image_path", "dataset"]].set_axis(["case_id", "image_path", "dataset"], axis=1)
                       for k in ("same", "opp")]
        cases = pd.concat(frames)
        self.cases = cases[cases["case_id"].astype(str) != ""].drop_duplicates("case_id").sort_values("case_id", kind="mergesort").reset_index(drop=True)
        shard = int(self.cfg["render"]["shard_size"])
        self.units = [f"original__{i:05d}" for i in range(0, len(self.cases), shard)]
        self.shard = shard

    def params(self) -> Dict:
        datasets = sorted(set(self.manifest["dataset"].astype(str)))
        return {"stage": GROUP, "version": RENDER_VERSION, "manifest": digest_file(manifest_csv(self.cfg, self.set_name)),
                "size": self.size,
                "modes": {d: dict(self.cfg["render"]["modes"])[d] for d in datasets}}

    def _row(self, condition: str, ident: str, case_id: str, question_id: str, arr: np.ndarray) -> Dict:
        path = os.path.join(self.dir, condition, f"{ident}.png")
        save_png(arr, path)
        return {"render_key": f"{condition}|{ident}", "condition": condition, "case_id": case_id, "question_id": question_id,
                "path": os.path.relpath(path, self.full["outputs_root"]), "digest": pixel_digest(arr)}

    def _original(self, image_path: str, dataset: str) -> np.ndarray:
        return render_image(self.full, image_path, dataset, self.size)

    def compute(self, unit: str) -> List[Dict]:
        from tqdm import tqdm
        kind, _, start = unit.partition("__")
        rows = []
        if kind == "original":
            part = self.cases.iloc[int(start):int(start) + self.shard]
            for r in tqdm(list(part.itertuples(index=False)), desc=f"[render] {self.set_name} {unit}", unit="image", leave=False):
                rows.append(self._row("original", r.case_id, r.case_id, "", self._original(r.image_path, r.dataset)))
        else:
            raise ValueError(f"unknown render unit {unit!r}")
        return rows


def _consolidate(cfg: Dict, set_name: str, renderer: _QuestionRenderer, rows: pd.DataFrame, params: Dict) -> int:
    expected = _expected_digests(cfg, set_name, renderer.main)
    rows = rows.sort_values("render_key", kind="mergesort").reset_index(drop=True)
    named = [expected.get(k, set()) for k in rows["render_key"]]
    rows["expected_digest"] = [",".join(sorted(d)) for d in named]
    rows["matches"] = ["unverified" if not d else ("yes" if d == {got} else "no") for d, got in zip(named, rows["digest"])]
    n_mismatch = int((rows["matches"] == "no").sum())
    table = render_table_csv(cfg, set_name)
    want = json.loads(json.dumps({**params, "n_mismatch": n_mismatch}))
    if write_csv_if_changed(rows, table) or read_build_params(table) != want:
        write_build_params(table, want)
    return n_mismatch


def read_render_table(full: Dict, set_name: str) -> pd.DataFrame:
    cfg = full[PROJECT]
    table = render_table_csv(cfg, set_name)
    stored = read_build_params(table) if os.path.exists(table) else None
    if stored is None:
        raise MissingInput(f"no renders of {set_name}; run main_render_questions: {table}")
    want = json.loads(json.dumps(_QuestionRenderer(full, set_name).params()))
    moved = [k for k, v in want.items() if stored.get(k) != v]
    if moved:
        raise MissingInput(f"the renders of {set_name} were built from other inputs ({', '.join(moved)}); run main_render_questions again")
    if int(stored.get("n_mismatch", 0)):
        raise MissingInput(f"{stored['n_mismatch']} renders of {set_name} differ from the images of the saved records, and the rendering stopped on them")
    return pd.read_csv(table, dtype=str, keep_default_na=False, low_memory=False)


def main_render_questions(cfg_path: str) -> None:
    from config.serde import read_config
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    status = status_path(cfg, GROUP)
    held, mismatched, missing = [], {}, {}

    def one_set(set_name: str, wait: bool) -> None:
        renderer = _QuestionRenderer(full, set_name)
        params = renderer.params()
        part = os.path.join(cfg["outputs"]["renders_dir"], "partials", set_name)
        df = run_units_resumable(part, f"{GROUP}__{set_name}", renderer.units, renderer.compute, progress_desc=f"[render] {set_name}",
                                 require_rows=True, use_claims=True, status_file=status, build_params=params, wait=wait)
        if df.attrs.get("n_skipped"):
            raise MissingInput(f"{df.attrs['n_skipped']} render unit(s) of {set_name} could not run")
        n = _consolidate(cfg, set_name, renderer, df, params)
        if n:
            mismatched[set_name] = n

    for set_name in render_sets(cfg):
        try:
            one_set(set_name, wait=False)
        except ClaimedElsewhere:
            held.append(set_name)
        except MissingInput as e:
            missing[set_name] = str(e)
    for set_name in held:
        try:
            one_set(set_name, wait=True)
        except ClaimedElsewhere:
            raise
        except MissingInput as e:
            missing[set_name] = str(e)
    append_status(status, f"{'incomplete' if missing else 'done'}; sets with renders unlike the saved images: {mismatched or 'none'}; sets that could not run: {sorted(missing) or 'none'}")
    if mismatched:
        raise GateFailure(f"renders differ from the images of the saved records in {mismatched}; the image tokens of these sets would not match the answers"
                          + (f"; sets that could not run: {sorted(missing)}" if missing else ""))
    if missing:
        first = next(iter(missing))
        raise MissingInput(f"{len(missing)} set(s) could not run ({', '.join(missing)}), first {first}: {missing[first]}")
