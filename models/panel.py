"""
models/panel.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import json
import os
from typing import Dict, List, Optional

import pandas as pd

from Inference.hub_utils import hub_timeout, prepare_hub
from Inference.resume_utils import MissingInput, append_status, read_jsonl, run_units_resumable, status_path, unit_cache_path, write_csv_if_changed


PROJECT = "Selfground"
FACTS_VERSION = 1
FACTS_GROUP = "model_facts"
FLOAT_DTYPES = ("F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2")
ENTRY_KEYS = ("hf_id", "load_id", "family")


def _cfg(cfg_path: str) -> Dict:
    from config.serde import read_config
    return read_config(cfg_path)[PROJECT]


def panel(cfg: Dict) -> List[Dict]:
    models = list(cfg["models"])
    names = [str(m["name"]) for m in models]
    families = {str(f) for f, _ in cfg["vision_prefixes"]}
    problems = []
    if len(models) != int(cfg["panel_size"]):
        problems.append(f"{len(models)} models, while panel_size is {cfg['panel_size']}")
    if len(set(names)) != len(names):
        problems.append("a model name repeats")
    problems += [f"{m['name']} has the family {m['family']}, which vision_prefixes does not list" for m in models if str(m["family"]) not in families]
    problems += [f"backbone {b} is not in the panel" for b in cfg["backbones"] if b not in names]
    if problems:
        raise ValueError("[panel] the models block of config.yaml is wrong: " + "; ".join(problems))
    return models


def model_entry(cfg: Dict, name: str) -> Dict:
    for m in panel(cfg):
        if m["name"] == name:
            return m
    raise KeyError(f"{name} is not in the panel of config.yaml")


def load_repo(entry: Dict) -> str:
    return str(entry.get("load_id") or entry["hf_id"])


def vision_prefixes(cfg: Dict, family: str) -> List[str]:
    for fam, prefixes in cfg["vision_prefixes"]:
        if fam == family:
            return [str(p) for p in prefixes]
    raise KeyError(f"vision_prefixes lists no family {family}")


def hub_token(cfg: Dict) -> Optional[str]:
    tok = str(cfg.get("hf_token") or "")
    if tok and set(tok) != {"x"}:
        return tok
    return os.environ.get(str(cfg["hf_token_env"])) or None


def facts_csv(cfg: Dict) -> str:
    return os.path.join(cfg["outputs"]["models_dir"], "model_facts.csv")


def read_facts(cfg: Dict) -> pd.DataFrame:
    path = facts_csv(cfg)
    if not os.path.exists(path):
        raise MissingInput(f"the model facts are absent; run main_model_facts: {path}")
    facts = pd.read_csv(path, low_memory=False, keep_default_na=False, dtype=str)
    absent = [m["name"] for m in panel(cfg) if m["name"] not in set(facts["model"])]
    if absent:
        raise MissingInput(f"the model facts lack {', '.join(absent[:5])}; run main_model_facts")
    return facts


def repo_facts(repo: str, token: Optional[str], prefixes: List[str]) -> Dict:
    from huggingface_hub import HfApi, get_safetensors_metadata, hf_hub_download
    from huggingface_hub.errors import GatedRepoError
    api = HfApi()
    timeout = hub_timeout()
    try:
        api.auth_check(repo, token=token)
        refused = False
    except GatedRepoError:
        refused = True
    info = api.model_info(repo, files_metadata=not refused, token=token, timeout=timeout)
    sizes = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
    out = {"revision": info.sha, "created": str(info.created_at or ""), "gated": str(info.gated), "access": "refused" if refused else "ok", "architectures": "",
           "model_type": "", "parameters_by_dtype": "", "parameters_float": "", "vision_tensors": "", "vision_shards": "", "vision_bytes": ""}
    if refused:
        return out
    with open(hf_hub_download(repo, "config.json", revision=info.sha, token=token)) as fh:
        release = json.load(fh)
    out["architectures"] = ",".join(release.get("architectures") or [])
    out["model_type"] = str(release.get("model_type", ""))
    meta = get_safetensors_metadata(repo, revision=info.sha, token=token)
    counts = {str(k): int(v) for k, v in meta.parameter_count.items()}
    out["parameters_by_dtype"] = json.dumps(counts, sort_keys=True)
    out["parameters_float"] = str(sum(v for k, v in counts.items() if k in FLOAT_DTYPES))
    weight_map = {name: shard for shard, fmeta in meta.files_metadata.items() for name in fmeta.tensors}
    vision = sorted(k for k in weight_map if k.startswith(tuple(prefixes)))
    shards = sorted({weight_map[k] for k in vision})
    out["vision_tensors"] = str(len(vision))
    out["vision_shards"] = json.dumps(shards)
    out["vision_bytes"] = str(sum(sizes.get(s, 0) for s in shards))
    return out


def _entry_of(row: Dict) -> Dict:
    return {k: (row.get(k) or "") for k in ENTRY_KEYS}


def _drop_moved_units(partial: str, models: List[Dict]) -> None:
    for m in models:
        path = unit_cache_path(partial, FACTS_GROUP, m["name"])
        if not os.path.exists(path):
            continue
        rows = read_jsonl(path, owner=FACTS_GROUP)
        want = {k: str(m.get(k) or "") for k in ENTRY_KEYS}
        if rows and _entry_of(rows[0]) != want:
            os.remove(path)
        elif rows and "refused" in (str(rows[0].get("hf_access")), str(rows[0].get("load_access"))):
            os.remove(path)


def main_model_facts(cfg_path: str) -> None:
    import httpx
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError
    cfg = _cfg(cfg_path)
    models = panel(cfg)
    timeout = str(int(cfg["hub"]["timeout_s"]))
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", timeout)
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", timeout)
    prepare_hub(float(cfg["hub"]["timeout_s"]))
    token = hub_token(cfg)
    partial = os.path.join(cfg["outputs"]["models_dir"], "facts_partial")
    _drop_moved_units(partial, models)
    status = status_path(cfg, FACTS_GROUP)

    def compute(name: str) -> List[Dict]:
        entry = model_entry(cfg, name)
        row = {"model": name, **{k: str(entry.get(k) or "") for k in ENTRY_KEYS}}
        try:
            hf = repo_facts(str(entry["hf_id"]), token, vision_prefixes(cfg, str(entry["family"])) if not entry.get("load_id") else [])
            row.update({f"hf_{k}": v for k, v in hf.items()})
            load = repo_facts(load_repo(entry), token, vision_prefixes(cfg, str(entry["family"]))) if entry.get("load_id") else hf
            row.update({f"load_{k}": v for k, v in load.items()})
        except (RepositoryNotFoundError, RevisionNotFoundError) as exc:
            raise ValueError(f"{name}: a repository of its config entry does not exist on the hub: {exc}") from exc
        except (OSError, httpx.TransportError) as exc:
            raise MissingInput(f"{name}: the hub did not answer ({type(exc).__name__}: {exc})")
        return [row]

    df = run_units_resumable(partial, FACTS_GROUP, [m["name"] for m in models], compute, progress_desc=f"[{FACTS_GROUP}]",
                             require_rows=True, use_claims=True, status_file=status, build_params={"stage": FACTS_GROUP, "version": FACTS_VERSION})
    if df.attrs.get("n_skipped"):
        raise MissingInput(f"{df.attrs['n_skipped']} model(s) could not be read from the hub; the table is written once every model is read")
    df = df.set_index("model").loc[[m["name"] for m in models]].reset_index()
    write_csv_if_changed(df, facts_csv(cfg))
    refused = df.loc[(df["hf_access"] == "refused") | (df["load_access"] == "refused"), "model"].tolist()
    append_status(status, f"table of {len(df)} models written; access refused for {len(refused)}")
