"""
data_loader/dev_renders.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
from typing import Dict, List

import pandas as pd

from data_loader.dev_sets import _variants, read_sample, sample_csv
from data_loader.render import pixel_digest, render_image, save_png
from data_loader.sets import dev_datasets, modality_config, taught_on
from Inference.resume_utils import (ClaimedElsewhere, MissingInput, append_status, digest_file, read_build_params, run_units_resumable, status_path,
                                    write_build_params, write_csv_if_changed)


PROJECT = "Selfground"
VERSION = 1
GROUP = "render_dev"


def dev_table_csv(cfg: Dict, dataset: str) -> str:
    return os.path.join(cfg["outputs"]["renders_dir"], "dev", f"render_table_{dataset}.csv")


def input_size(cfg: Dict, dataset: str) -> int:
    modalities = {m for m, _, _ in taught_on(cfg, dataset)}
    if len(modalities) != 1:
        raise ValueError(f"{dataset} serves the modalities {sorted(modalities)}; one input size is needed")
    return int(modality_config(cfg, modalities.pop())["input_size"])


def dev_images(cfg: Dict, dataset: str, seeds: List[int], variants: List[str]) -> pd.DataFrame:
    frames = [read_sample(cfg, dataset, int(seed), v)[["case_id", "image_path", "dataset"]] for seed in seeds for v in variants]
    images = pd.concat(frames, ignore_index=True)
    paths = images.groupby("case_id")["image_path"].nunique()
    if images["case_id"].isna().any() or images["image_path"].isna().any() or (paths > 1).any():
        raise ValueError(f"{dataset}: a case id names 2 images in the samples")
    return images.drop_duplicates("case_id").sort_values("case_id", kind="mergesort").reset_index(drop=True)


def _params(cfg: Dict, dataset: str) -> Dict:
    samples = {f"{s}/{v}": digest_file(sample_csv(cfg, dataset, int(s), v)) for s in cfg["dev"]["seeds"] for v, *_ in _variants(cfg)}
    return {"stage": GROUP, "version": VERSION, "dataset": dataset, "size": input_size(cfg, dataset), "mode": dict(cfg["render"]["modes"])[dataset],
            "samples": samples}


def read_dev_renders(full: Dict, dataset: str) -> pd.DataFrame:
    cfg = full[PROJECT]
    table = dev_table_csv(cfg, dataset)
    stored = read_build_params(table) if os.path.exists(table) else None
    if stored is None:
        raise MissingInput(f"no development renders of {dataset}; run main_render_dev: {table}")
    if stored != _params(cfg, dataset):
        raise MissingInput(f"the development renders of {dataset} were built from other samples; run main_render_dev again")
    return pd.read_csv(table, dtype=str, keep_default_na=False, low_memory=False)


def main_render_dev(cfg_path: str) -> None:
    from config.serde import read_config
    from tqdm import tqdm
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    status, held, skipped = status_path(cfg, GROUP), [], []
    shard = int(cfg["render"]["shard_size"])

    def one(dataset: str, wait: bool) -> None:
        images = dev_images(cfg, dataset, cfg["dev"]["seeds"], [v[0] for v in _variants(cfg)])
        params, size = _params(cfg, dataset), input_size(cfg, dataset)
        folder = os.path.join(cfg["outputs"]["renders_dir"], "dev", dataset)
        units = [f"shard__{i:06d}" for i in range(0, len(images), shard)]

        def compute(unit: str) -> List[Dict]:
            start = int(unit.split("__")[1])
            rows = []
            for r in tqdm(list(images.iloc[start:start + shard].itertuples(index=False)), desc=f"[render_dev] {dataset} {unit}", unit="image", leave=False):
                arr = render_image(full, r.image_path, dataset, size)
                path = os.path.join(folder, f"{r.case_id}.png")
                save_png(arr, path)
                rows.append({"case_id": r.case_id, "path": os.path.relpath(path, full["outputs_root"]), "digest": pixel_digest(arr)})
            return rows
        part = os.path.join(cfg["outputs"]["renders_dir"], "dev", "partials", dataset)
        df = run_units_resumable(part, f"{GROUP}__{dataset}", units, compute, progress_desc=f"[render_dev] {dataset}", require_rows=True, use_claims=True,
                                 status_file=status, build_params=params, wait=wait)
        if df.attrs.get("n_skipped"):
            raise MissingInput(f"{df.attrs['n_skipped']} render unit(s) of {dataset} could not run")
        df = df.sort_values("case_id", kind="mergesort").reset_index(drop=True)
        if df["case_id"].tolist() != images["case_id"].tolist():
            raise RuntimeError(f"{dataset}: the rendered images differ from the images of the samples")
        table = dev_table_csv(cfg, dataset)
        if write_csv_if_changed(df, table) or read_build_params(table) != params:
            write_build_params(table, params)

    for dataset in dev_datasets(cfg):
        try:
            one(dataset, wait=False)
        except ClaimedElsewhere:
            held.append(dataset)
        except MissingInput as e:
            skipped.append(f"{dataset} ({e})")
    for dataset in held:
        one(dataset, wait=True)
    append_status(status, f"done; datasets waiting for their inputs: {len(skipped)}")
    if skipped:
        raise MissingInput(f"{len(skipped)} dataset(s) could not be rendered, first: {skipped[0]}")
