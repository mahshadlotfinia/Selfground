"""
features/extract.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import json
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_loader.render import read_render_table, render_sets
from data_loader.source_inputs import read_manifest, served_image_tokens
from Inference.hub_utils import cached_weights, purge_downloaded, purge_tensor_cache
from Inference.resume_utils import GateFailure, MissingInput, append_status, run_build_unit, run_build_units, status_path, write_csv_atomic, write_npz_atomic
from models.vision_tokens import VisionTokens, model_meta, vision_cache_dir


PROJECT = "Selfground"
VERSION = 1
STAGE = "image_tokens"


def features_npz(cfg: Dict, model: str, set_name: str) -> str:
    return os.path.join(cfg["outputs"]["features_dir"], model, f"{set_name}.npz")


def summary_csv(cfg: Dict, model: str) -> str:
    return os.path.join(cfg["outputs"]["features_dir"], model, "summary.csv")


def _digest(values) -> str:
    h = hashlib.blake2b(digest_size=16)
    for v in values:
        h.update(repr(v).encode())
        h.update(b"\0")
    return h.hexdigest()


def question_images(full: Dict, set_name: str) -> pd.DataFrame:
    cfg = full[PROJECT]
    table = read_render_table(full, set_name)
    cases = sorted(set(read_manifest(cfg, set_name, usecols=["case_id"])["case_id"]))
    originals = table[table["condition"] == "original"].set_index("case_id")
    absent = [c for c in cases if c not in originals.index]
    if absent:
        raise MissingInput(f"{len(absent)} question images of {set_name} have no render, first {absent[0]}; run main_render_questions")
    rows = originals.loc[cases]
    unverified = rows.index[rows["matches"] != "yes"].tolist()
    if unverified:
        raise ValueError(f"{len(unverified)} question images of {set_name} have no digest equal to a saved record, first {unverified[0]}")
    return pd.DataFrame({"case_id": cases, "path": [os.path.join(full["outputs_root"], p) for p in rows["path"]], "digest": rows["digest"].tolist()})


def _stamp(params: Dict) -> Dict[str, str]:
    return {k: json.dumps(v, sort_keys=True) for k, v in params.items()}


def member_shape(path: str, member: str) -> Optional[tuple]:
    from numpy.lib import format as npformat
    try:
        with zipfile.ZipFile(path) as zf, zf.open(member + ".npy") as f:
            version = npformat.read_magic(f)
            return (npformat.read_array_header_1_0(f) if version == (1, 0) else npformat.read_array_header_2_0(f))[0]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None


def features_current(path: str, ids: List[str], width: int, params: Dict) -> Optional[str]:
    if not os.path.exists(path):
        return "absent"
    shape = member_shape(path, "features")
    if shape != (len(ids), int(width)):
        return f"shape {shape}, not ({len(ids)}, {width})"
    try:
        with np.load(path, allow_pickle=False) as z:
            if [str(x) for x in z["case_ids"]] != list(ids):
                return "other images"
            stored = {k[4:]: str(z[k]) for k in z.files if k.startswith("_bp_")}
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        return f"unreadable ({type(e).__name__}: {e})"
    moved = [k for k, v in _stamp(params).items() if stored.get(k) not in (None, v)]
    return f"built under other parameters: {moved}" if moved else None


def _set_params(meta: Dict, set_name: str, images: pd.DataFrame) -> Dict:
    return {"stage": STAGE, "version": VERSION, "model": meta["model"], "repo": meta["repo"], "revision": meta["revision"], "family": meta["family"],
            "processor": meta["processor"], "processor_kwargs": meta["processor_kwargs"], "precision": "bf16", "width": int(meta["width"]),
            "set": set_name, "images": _digest(zip(images["case_id"], images["digest"]))}


def _load_image(path: str):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def _check_prompt_tokens(cfg: Dict, encoder, meta: Dict, set_name: str, first_path: str) -> Dict:
    image = _load_image(first_path)
    references = {int(size): str(s) for size, s in cfg["features"]["served_reference"]}
    if image.width != image.height or image.width not in references:
        raise ValueError(f"{set_name}: the renders are {image.width} x {image.height} pixels, and features.served_reference names no saved set of that size")
    served = served_image_tokens(cfg, references[image.width], meta["model"])
    prompt = int(encoder.template_delta(image))
    if abs(prompt - served) > 0.5:
        raise GateFailure(f"{meta['model']} on {set_name}: one image adds {prompt} prompt tokens through the release's processor and template, while the served "
                          f"model's records show {served:g}; the images are not processed as the study's model processed them")
    return {"prompt": prompt, "served": served}


def _encode(encoder, paths: List[str], settings: Dict, label: str) -> Tuple[np.ndarray, np.ndarray]:
    from tqdm import tqdm
    from Inference.gpu_utils import in_halves
    feats, counts = [], []
    batch = int(settings["batch_size"])
    with ThreadPoolExecutor(max_workers=int(settings["num_workers"])) as pool:
        for start in tqdm(range(0, len(paths), batch), desc=label, unit="batch", leave=False):
            images = list(pool.map(_load_image, paths[start:start + batch]))
            for f, c in in_halves(lambda a, b: encoder.encode(images[a:b]), len(images), label):
                feats.append(f)
                counts.append(c)
    return np.concatenate(feats).astype(np.float32), np.concatenate(counts).astype(np.int32)


def _build_set(cfg: Dict, encoder: Callable[[], object], meta: Dict, set_name: str, images: pd.DataFrame, params: Dict) -> Dict:
    settings = cfg["features"]
    out, ids, width = features_npz(cfg, meta["model"], set_name), images["case_id"].tolist(), int(meta["width"])
    reason = features_current(out, ids, width, params)
    if reason is None:
        with np.load(out) as z:
            return {"set": set_name, "n_images": len(ids), "width": width, "image_tokens": int(z["n_tokens"][0]), "prompt_tokens": int(z["prompt_tokens"]),
                    "served_tokens": float(z["served_tokens"])}
    partial = out[:-len(".npz")] + ".partial"
    os.makedirs(partial, exist_ok=True)
    stamp = {f"_bp_{k}": np.array(v) for k, v in _stamp(params).items()}
    pieces, check, size = [], None, int(settings["shard_size"])
    for k, start in enumerate(range(0, len(ids), size)):
        shard, part = os.path.join(partial, f"shard_{k:05d}.npz"), slice(start, start + size)
        if features_current(shard, ids[part], width, params) is None:
            with np.load(shard) as z:
                pieces.append((z["features"], z["n_tokens"], int(z["prompt_tokens"]), float(z["served_tokens"])))
            continue
        if check is None:
            check = _check_prompt_tokens(cfg, encoder(), meta, set_name, images["path"].iloc[0])
        feats, counts = _encode(encoder(), images["path"].tolist()[part], settings, f"[{STAGE}] {meta['model']} {set_name} shard {k}")
        if not np.isfinite(feats).all():
            raise RuntimeError(f"{meta['model']} {set_name} shard {k}: {int((~np.isfinite(feats).all(axis=1)).sum())} images have non-finite features in bf16")
        write_npz_atomic(shard, features=feats, case_ids=np.array(ids[part]), n_tokens=counts, prompt_tokens=np.array(check["prompt"]),
                         served_tokens=np.array(check["served"]), **stamp)
        pieces.append((feats, counts, check["prompt"], check["served"]))
    feats, counts = np.concatenate([p[0] for p in pieces]), np.concatenate([p[1] for p in pieces])
    if len(set(counts.tolist())) != 1:
        raise RuntimeError(f"{meta['model']} {set_name}: images of one input size gave {sorted(set(counts.tolist()))} image tokens")
    write_npz_atomic(out, features=feats, case_ids=np.array(ids), n_tokens=counts, prompt_tokens=np.array(pieces[0][2]), served_tokens=np.array(pieces[0][3]), **stamp)
    shutil.rmtree(partial, ignore_errors=True)
    row = {"set": set_name, "n_images": len(ids), "width": width, "image_tokens": int(counts[0]), "prompt_tokens": pieces[0][2], "served_tokens": pieces[0][3]}
    append_status(status_path(cfg, STAGE), f"{meta['model']} {set_name}: {len(ids)} images, width {width}, {row['image_tokens']} image tokens each")
    return row


def main_image_tokens(cfg_path: str, model: str) -> None:
    from config.serde import read_config
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    from Inference.hub_utils import prepare_hub
    prepare_hub(float(cfg["hub"]["timeout_s"]))
    images, absent = {}, []
    for set_name in render_sets(cfg):
        try:
            images[set_name] = question_images(full, set_name)
        except MissingInput as e:
            absent.append(f"{set_name} ({e})")
    meta = model_meta(cfg, model)
    params = {s: _set_params(meta, s, df) for s, df in images.items()}
    summary = summary_csv(cfg, model)
    state: Dict = {}

    def encoder():
        if "encoder" not in state:
            from Inference.gpu_utils import gpu_device
            state["encoder"] = VisionTokens(cfg, meta, gpu_device(cfg, f"{STAGE} {model}"))
        return state["encoder"]

    def valid() -> bool:
        return os.path.exists(summary) and all(features_current(features_npz(cfg, model, s), images[s]["case_id"].tolist(), int(meta["width"]), params[s]) is None
                                               for s in images)

    def build() -> None:
        before = cached_weights(meta["repo"])
        try:
            rows = [_build_set(cfg, encoder, meta, s, images[s], params[s]) for s in images]
        finally:
            if "encoder" in state:
                state.pop("encoder").release()
                purge_downloaded(meta["repo"], before, bool(cfg["features"]["purge_hf_cache_after_use"]))
        purge_tensor_cache(meta["repo"], vision_cache_dir(cfg), bool(cfg["features"]["purge_hf_cache_after_use"]))
        if absent:
            raise MissingInput(f"{model}: {len(images)} set(s) done and {len(absent)} without renders: {'; '.join(absent[:3])}")
        write_csv_atomic(pd.DataFrame(rows), summary)

    unit = {"stage": STAGE, "version": VERSION, "model": model, "sets": _digest(sorted((s, json.dumps(p, sort_keys=True)) for s, p in params.items()))}
    tag = f"{STAGE}_{model}"
    run_build_units([(tag, lambda wait: run_build_unit(cfg, tag, summary, unit, valid, build, wait=wait))], f"[{STAGE}] {model}")
