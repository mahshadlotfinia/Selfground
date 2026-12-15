"""
inference/answers.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import json
import os
import shutil
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from data_loader.dev_renders import dev_images, read_dev_renders
from data_loader.dev_sets import backbone_variants
from data_loader.sets import dev_datasets, taught_on
from data_loader.source_inputs import read_manifest
from features.extract import _build_set, _load_image, _set_params, features_npz
from Inference.hub_utils import cached_weights, purge_downloaded, purge_tensor_cache
from Inference.resume_utils import MissingInput, append_status, read_build_params, run_build_unit, run_build_units, status_path, write_npz_atomic
from models.vision_tokens import VisionTokens, model_meta, vision_cache_dir


PROJECT = "Selfground"
VERSION = 1
STAGE = "backbone_inputs"


def answers_npz(cfg: Dict, model: str, name: str) -> str:
    return os.path.join(cfg["outputs"]["answers_dir"], model, f"{name}.npz")


def finding_wording(cfg: Dict, modality: str, finding: str) -> Dict[str, str]:
    q = read_manifest(cfg, modality, usecols=["finding", "display", "noun", "template"])
    rows = q[q["finding"] == finding].drop_duplicates(["display", "noun", "template"])
    if len(rows) != 1:
        raise ValueError(f"{modality}/{finding} has {len(rows)} wordings in its question set")
    return {k: str(rows.iloc[0][k]) for k in ("display", "noun", "template")}


def dev_render_rows(full: Dict, dataset: str, backbone: str) -> pd.DataFrame:
    cfg = full[PROJECT]
    images = dev_images(cfg, dataset, cfg["dev"]["seeds"], backbone_variants(cfg, backbone))
    table = read_dev_renders(full, dataset).set_index("case_id")
    absent = [c for c in images["case_id"] if c not in table.index]
    if absent:
        raise MissingInput(f"{len(absent)} development images of {dataset} have no render, first {absent[0]}; run main_render_dev")
    rows = table.loc[images["case_id"]]
    return pd.DataFrame({"case_id": images["case_id"].tolist(), "path": [os.path.join(full["outputs_root"], p) for p in rows["path"]], "digest": rows["digest"].tolist()})


def _answers_params(cfg: Dict, meta: Dict, dataset: str, images: pd.DataFrame, wordings: Dict) -> Dict:
    from features.extract import _digest
    from inference.engine import template_kwargs
    return {"stage": STAGE, "version": VERSION, "model": meta["model"], "repo": meta["repo"], "revision": meta["revision"], "processor": meta["processor"],
            "processor_kwargs": meta["processor_kwargs"], "template_kwargs": template_kwargs(cfg, meta["model"]), "dataset": dataset,
            "images": _digest(zip(images["case_id"], images["digest"])), "wordings": wordings, "prompts": cfg["prompts"], "parser": cfg["parser"],
            "describe_tokens": int(cfg["inference"]["describe_tokens"])}


def _stamp(params: Dict) -> Dict[str, str]:
    return {k: json.dumps(v, sort_keys=True) for k, v in params.items()}


def _current(path: str, ids: List[str], stamp: Dict[str, str]) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            stored = {k[4:]: str(z[k]) for k in z.files if k.startswith("_bp_")}
            same = [str(x) for x in z["case_ids"]] == list(ids)
    except (OSError, ValueError, KeyError):
        return False
    return same and all(stored.get(k) in (None, v) for k, v in stamp.items())


def _answer_shard(cfg: Dict, backbone, images: pd.DataFrame, wordings: Dict[str, Dict], label: str) -> Dict[str, np.ndarray]:
    from tqdm import tqdm
    from Inference.gpu_utils import in_halves
    from inference.engine import question_text
    batch, k = int(cfg["inference"]["batch_size"]), int(cfg["inference"]["describe_tokens"])
    findings_ = list(wordings)
    p = np.zeros((len(images), len(findings_)))
    describe = np.full((len(images), k), -1, dtype=np.int32)
    paths = images["path"].tolist()
    nouns = {w["noun"] for w in wordings.values()}
    if len(nouns) != 1:
        raise ValueError(f"{label}: the taught findings of one dataset name {sorted(nouns)}")
    request = cfg["prompts"]["describe"].format(noun=nouns.pop())
    for start in tqdm(range(0, len(paths), batch), desc=label, unit="batch", leave=False):
        imgs = [_load_image(x) for x in paths[start:start + batch]]
        for j, f in enumerate(findings_):
            text = question_text(cfg, wordings[f])
            p[start:start + len(imgs), j] = np.concatenate(in_halves(lambda a, b: backbone.p_yes(imgs[a:b], [text] * (b - a)), len(imgs), label))
        greedy = [x for part in in_halves(lambda a, b: backbone.greedy(imgs[a:b], [request] * (b - a), k), len(imgs), label) for x in part]
        for i, ids in enumerate(greedy):
            describe[start + i, :len(ids)] = ids[:k]
    if not np.isfinite(p).all():
        raise RuntimeError(f"{label}: non-finite P(Yes)")
    return {"p_yes": p.astype(np.float32), "describe": describe}


def _answers_unit(cfg: Dict, state: Dict, load: Callable[[], object], meta: Dict, dataset: str, images: pd.DataFrame, wordings: Dict) -> None:
    out = answers_npz(cfg, meta["model"], f"dev_{dataset}")
    stamp = _stamp(_answers_params(cfg, meta, dataset, images, wordings))
    part = out[:-len(".npz")] + ".partial"
    os.makedirs(part, exist_ok=True)
    size, ids, pieces = int(cfg["render"]["shard_size"]), images["case_id"].tolist(), []
    for k, start in enumerate(range(0, len(ids), size)):
        shard = os.path.join(part, f"shard_{k:05d}.npz")
        if not _current(shard, ids[start:start + size], stamp):
            res = _answer_shard(cfg, load(), images.iloc[start:start + size], wordings, f"[{STAGE}] {meta['model']} {dataset} shard {k}")
            write_npz_atomic(shard, case_ids=np.array(ids[start:start + size]), **res, **{f"_bp_{x}": np.array(v) for x, v in stamp.items()})
        with np.load(shard) as z:
            pieces.append((z["p_yes"], z["describe"]))
    write_npz_atomic(out, case_ids=np.array(ids), findings=np.array(list(wordings)), p_yes=np.concatenate([x[0] for x in pieces]),
                     describe=np.concatenate([x[1] for x in pieces]), **{f"_bp_{x}": np.array(v) for x, v in stamp.items()})
    shutil.rmtree(part, ignore_errors=True)
    append_status(status_path(cfg, STAGE), f"{meta['model']} dev_{dataset}: {len(ids)} images, {len(wordings)} findings answered")


def read_dev_answers(cfg: Dict, model: str, dataset: str) -> Dict[str, np.ndarray]:
    path = answers_npz(cfg, model, f"dev_{dataset}")
    if not os.path.exists(path):
        raise MissingInput(f"no frozen answers of {model} on the development images of {dataset}; run main_backbone_inputs")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if not k.startswith("_bp_")}


def main_backbone_inputs(cfg_path: str, backbone: str) -> None:
    from config.serde import read_config
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    from Inference.hub_utils import prepare_hub
    prepare_hub(float(cfg["hub"]["timeout_s"]))
    if backbone not in cfg["backbones"]:
        raise ValueError(f"{backbone} is not a backbone of config.yaml")
    meta = model_meta(cfg, backbone)
    rows, skipped = {}, []
    for d in dev_datasets(cfg):
        try:
            rows[d] = dev_render_rows(full, d, backbone)
        except MissingInput as e:
            skipped.append(f"{d} ({e})")
    state: Dict = {}

    def encoder():
        if "encoder" not in state:
            from Inference.gpu_utils import gpu_device
            state["encoder"] = VisionTokens(cfg, meta, gpu_device(cfg, f"{STAGE} {backbone}"))
        return state["encoder"]

    def token_attempt(d: str):
        name = f"dev_{d}"
        params = _set_params(meta, name, rows[d])
        path = features_npz(cfg, backbone, name)
        tag = f"{STAGE}_tokens__{backbone}__{d}"
        return tag, lambda wait: run_build_unit(cfg, tag, path, params, lambda: os.path.exists(path), lambda: _build_set(cfg, encoder, meta, name, rows[d], params),
                                                wait=wait)
    try:
        run_build_units([token_attempt(d) for d in rows], f"[{STAGE}] {backbone} image tokens")
    finally:
        if "encoder" in state:
            state.pop("encoder").release()
    purge_tensor_cache(meta["repo"], vision_cache_dir(cfg), bool(cfg["features"]["purge_hf_cache_after_use"]))
    before = cached_weights(meta["repo"])

    def backbone_model():
        if "backbone" not in state:
            from Inference.gpu_utils import gpu_device
            from inference.engine import Backbone
            state["backbone"] = Backbone(cfg, meta, gpu_device(cfg, f"{STAGE} {backbone}"))
        return state["backbone"]

    def answer_attempt(d: str):
        modality = taught_on(cfg, d)[0][0]
        wordings = {f: finding_wording(cfg, m, f) for m, f, _ in taught_on(cfg, d)}
        params = _answers_params(cfg, meta, d, rows[d], wordings)
        path = answers_npz(cfg, backbone, f"dev_{d}")
        tag = f"{STAGE}_answers__{backbone}__{d}"
        if any(m != modality for m, _, _ in taught_on(cfg, d)):
            raise ValueError(f"{d} serves more than one modality")
        return tag, lambda wait: run_build_unit(cfg, tag, path, params, lambda: os.path.exists(path),
                                                lambda: _answers_unit(cfg, state, backbone_model, meta, d, rows[d], wordings), wait=wait)
    try:
        run_build_units([answer_attempt(d) for d in rows], f"[{STAGE}] {backbone} frozen answers")
    finally:
        if "backbone" in state:
            state.pop("backbone").release()
            purge_downloaded(meta["repo"], before, bool(cfg["inference"]["purge_backbone_weights"]))
    if skipped:
        raise MissingInput(f"{backbone}: {len(skipped)} dataset(s) wait for their renders, first {skipped[0]}")


ANSWERS_VERSION = 2
ANSWER_COLUMNS = ["qid", "task", "set", "finding", "label", "p_yes", "answer", "reference", "stamp"]


def model_label_kind(cfg: Dict, label: str) -> Dict:
    from training.runs import parse_run, setting_spec
    if label in cfg["backbones"]:
        return {"backbone": label, "run": None, "plan": None, "seed": None}
    backbone, setting, seed = parse_run(cfg, label)
    return {"backbone": backbone, "run": label, "plan": setting_spec(cfg, setting), "seed": seed}


def _adapter_identity(cfg: Dict, run: Optional[str]) -> Optional[Dict]:
    from training.runs import run_dir
    if run is None:
        return None
    done = os.path.join(run_dir(cfg, run), "done.flag")
    if not os.path.exists(done):
        raise MissingInput(f"{run} has not finished training; run main_train_run for it")
    with open(done) as fh:
        return json.load(fh)


def _image(full: Dict, row) -> object:
    from data_loader.dev_renders import input_size
    from data_loader.render import benchmark_input, load_source, render_image, to_input
    from PIL import Image
    cfg = full[PROJECT]
    if not row["image"]:
        return None
    if row["source"] == "":
        return _load_image(row["image"])
    if row["source"] == "mimic":
        with Image.open(row["image"]) as im:
            return Image.fromarray(to_input(np.asarray(im.convert("RGB")), "direct", int(cfg["answers"]["mimic_size"])))
    if row["source"] == "benchmark":
        return Image.fromarray(benchmark_input(load_source(row["image"], full["datasets_root"]), int(cfg["answers"]["benchmark_max_side"])))
    if "@" in row["source"]:
        dataset, size, mode = row["source"].split("@")
        return Image.fromarray(to_input(load_source(row["image"], full["datasets_root"]), mode, int(size)))
    return Image.fromarray(render_image(full, row["image"], row["source"], input_size(cfg, row["source"])))


def _image_file(full: Dict, row) -> Optional[str]:
    if not row["image"]:
        return None
    if row["source"] in ("", "mimic") or os.path.isabs(row["image"]):
        return row["image"]
    return os.path.join(full["datasets_root"], str(row["image"]).split("#", 1)[0])


def _image_features(full: Dict, state: Dict, backbone: str, rows: List[Dict], device: str) -> Dict[str, np.ndarray]:
    from Inference.gpu_utils import in_halves
    cfg = full[PROJECT]
    files, done = state.setdefault("feature_files", {}), state.setdefault("extracted", {})
    out, missing = {}, []
    for r in rows:
        s = r["set"]
        if s not in files:
            path = features_npz(cfg, backbone, s)
            files[s] = None
            if os.path.exists(path):
                with np.load(path, allow_pickle=False) as z:
                    files[s] = (z["features"].astype(np.float64), {str(c): i for i, c in enumerate(z["case_ids"])})
        hit = files[s]
        if hit is not None and r["case"] and r["case"] in hit[1]:
            out[r["qid"]] = hit[0][hit[1][r["case"]]]
        elif r["image"] in done:
            out[r["qid"]] = done[r["image"]]
        else:
            missing.append(r)
    if missing:
        if "extractor" not in state:
            state["extractor"] = VisionTokens(cfg, model_meta(cfg, backbone), device)
        extractor, batch = state["extractor"], int(cfg["features"]["batch_size"])
        for b0 in range(0, len(missing), batch):
            part = missing[b0:b0 + batch]
            images = [_image(full, r) for r in part]
            feats = np.concatenate([f for f, _ in in_halves(lambda a, b: extractor.encode(images[a:b]), len(images), f"answers evidence {backbone}")])
            if not np.isfinite(feats).all():
                raise RuntimeError(f"{backbone}: {int((~np.isfinite(feats).all(axis=1)).sum())} images without stored image tokens have non-finite image tokens in bf16")
            for r, f in zip(part, feats):
                done[r["image"]] = f.astype(np.float64)
                out[r["qid"]] = done[r["image"]]
    return out


def _evidence_scores(full: Dict, state: Dict, backbone: str, seed: int, rows: pd.DataFrame, device: str) -> Dict[str, np.ndarray]:
    from data_loader.sets import dev_dataset, findings
    from training.teacher import read_teacher
    cfg = full[PROJECT]
    teacher = read_teacher(cfg, backbone, "main", "fused", seed)
    order = [f for d in dev_datasets(cfg) for _, f, _ in taught_on(cfg, d)]
    by_finding = {f: (m, fc) for m, f, fc in findings(cfg)}
    keep = [r for r in rows.to_dict("records") if r["image"] and r["finding"] in by_finding and f"{dev_dataset(by_finding[r['finding']][1])}__mu" in teacher]
    feats = _image_features(full, state, backbone, keep, device)
    out = {}
    for r in keep:
        d = dev_dataset(by_finding[r["finding"]][1])
        z = (feats[r["qid"]] - teacher[f"{d}__mu"]) / teacher[f"{d}__sd"]
        v = np.zeros(len(order), dtype=np.float32)
        for _, f, _ in taught_on(cfg, d):
            if f"{d}__{f}__w" in teacher:
                v[order.index(f)] = float(z @ teacher[f"{d}__{f}__w"] + float(teacher[f"{d}__{f}__b"]))
        out[r["qid"]] = v
    return out


class Answerer:

    def __init__(self, cfg: Dict, label: str, device: str):
        from inference.engine import Backbone
        kind = model_label_kind(cfg, label)
        self.cfg, self.kind = cfg, kind
        self.bb = Backbone(cfg, model_meta(cfg, kind["backbone"]), device)
        self.evidence = None
        if kind["run"] is not None:
            import torch
            from peft import PeftModel
            from training.runs import run_dir
            folder = run_dir(cfg, kind["run"])
            peft = PeftModel.from_pretrained(self.bb.model, os.path.join(folder, "adapter"))
            self.bb.model = peft.base_model.model.eval()
            if kind["plan"]["evidence"]:
                from training.train import EVIDENCE_TEXT, EvidenceTokens, evidence_prefix
                ids = self.bb.processor.tokenizer.encode(EVIDENCE_TEXT, add_special_tokens=False)
                state = torch.load(os.path.join(folder, "evidence.pt"), map_location="cpu", weights_only=True)
                n_scores = state["weight"].shape[1]
                self.evidence = EvidenceTokens(self.bb.model, n_scores, int(cfg["training"]["evidence_tokens"]), ids[0], 0)
                self.evidence.map.load_state_dict(state)
                self.prefix = evidence_prefix(self.evidence.n_tokens)

    def answer(self, images: List, rows: List, mode: str, scores: Optional[Dict] = None) -> Dict[str, List]:
        import torch
        texts = [r["text"] for r in rows]
        if self.evidence is not None:
            texts = [self.prefix + t for t in texts]
            vec = [scores.get(r["qid"]) if scores else None for r in rows]
            self.evidence.scores = torch.tensor(np.stack([v if v is not None else np.zeros(self.evidence.map.in_features, np.float32) for v in vec]),
                                                device=self.bb.device)
        try:
            if mode == "p_yes":
                return {"p_yes": self.bb.p_yes(images, texts).tolist(), "answer": [""] * len(rows)}
            ids = self.bb.greedy(images, texts, int(self.cfg["inference"]["generate_tokens"]))
            return {"p_yes": [None] * len(rows), "answer": [self.bb.processor.tokenizer.decode(x, skip_special_tokens=True) for x in ids]}
        finally:
            if self.evidence is not None:
                self.evidence.scores = None

    def release(self) -> None:
        self.bb.release()


def answers_jsonl(cfg: Dict, label: str, task: str, set_name: str) -> str:
    return os.path.join(cfg["outputs"]["answers_dir"], label, f"{task}__{set_name}.jsonl")


def _answer_params(cfg: Dict, label: str, kind: Dict, adapter: Optional[Dict], task: str, set_name: str, questions: pd.DataFrame) -> Dict:
    from features.extract import _digest
    from inference.engine import template_kwargs
    meta = model_meta(cfg, kind["backbone"])
    return {"stage": "answers", "version": ANSWERS_VERSION, "label": label, "repo": meta["repo"], "revision": meta["revision"], "processor": meta["processor"],
            "template_kwargs": template_kwargs(cfg, kind["backbone"]), "adapter": (adapter or {}).get("adapter"), "evidence": (adapter or {}).get("evidence"),
            "task": task, "set": set_name, "questions": _digest(zip(questions["qid"], questions["text"], questions["image"], questions["mode"], questions["source"])),
            "prompts": cfg["prompts"], "parser": cfg["parser"], "inference": {k: cfg["inference"][k] for k in ("generate_tokens",)}}


def _answer_unit(full: Dict, state: Dict, load: Callable[[], object], label: str, task: str, set_name: str, questions: pd.DataFrame, stamp: Dict[str, str]) -> None:
    from Inference.gpu_utils import in_halves
    from Inference.resume_utils import read_jsonl, write_jsonl_atomic
    from tqdm import tqdm
    cfg = full[PROJECT]
    out = answers_jsonl(cfg, label, task, set_name)
    part = out[:-len(".jsonl")] + ".partial"
    os.makedirs(part, exist_ok=True)
    size, batch = int(cfg["inference"]["shard_size"]), int(cfg["inference"]["batch_size"])
    records: List[Dict] = []
    for k, start in enumerate(range(0, len(questions), size)):
        chunk = questions.iloc[start:start + size]
        shard = os.path.join(part, f"shard_{k:05d}.jsonl")
        expected = chunk["qid"].tolist()
        done = read_jsonl(shard, owner="answers") if os.path.exists(shard) else []
        if [r["qid"] for r in done] == expected and all(r.get("stamp") == stamp["unit"] for r in done):
            records += done
            continue
        first = next((_image_file(full, r) for r in chunk.to_dict("records") if r["image"]), None)
        if first is not None and not os.path.exists(first):
            raise MissingInput(f"{label} {task} {set_name}: the image {first} is absent")
        model = load()
        scores = _evidence_scores(full, state, model.kind["backbone"], model.kind["seed"], chunk, model.bb.device) if model.evidence is not None else None
        rows_out = []
        for mode, g in chunk.groupby("mode", sort=False):
            rows = g.to_dict("records")
            for b0 in tqdm(range(0, len(rows), batch), desc=f"[answers] {label} {task} {set_name} shard {k}", unit="batch", leave=False):
                part_rows = rows[b0:b0 + batch]
                images = [_image(full, r) for r in part_rows]
                res = in_halves(lambda a, b: model.answer(images[a:b], part_rows[a:b], mode, scores), len(part_rows), f"answers {label}")
                p = [x for r_ in res for x in r_["p_yes"]]
                ans = [x for r_ in res for x in r_["answer"]]
                for r, py, an in zip(part_rows, p, ans):
                    rows_out.append({"qid": r["qid"], "task": task, "set": set_name, "finding": r["finding"], "label": int(r["label"]), "p_yes": py, "answer": an,
                                     "reference": r["reference"], "stamp": stamp["unit"]})
        order = {q: i for i, q in enumerate(expected)}
        rows_out.sort(key=lambda x: order[x["qid"]])
        write_jsonl_atomic(shard, rows_out)
        records += rows_out
    write_jsonl_atomic(out, records)
    shutil.rmtree(part, ignore_errors=True)
    append_status(status_path(cfg, "answers"), f"{label} {task} {set_name}: {len(records)} answers")


def read_model_answers(cfg: Dict, label: str, task: str, set_name: str) -> pd.DataFrame:
    from Inference.resume_utils import read_jsonl
    path = answers_jsonl(cfg, label, task, set_name)
    params = read_build_params(path)
    if params is None:
        raise MissingInput(f"no answers of {label} for {task} on {set_name}; run main_answers for it")
    run = model_label_kind(cfg, label)["run"]
    if run is not None:
        now = _adapter_identity(cfg, run)
        if any(params.get(k) not in (None, now.get(k)) for k in ("adapter", "evidence")):
            raise MissingInput(f"the answers of {label} for {task} on {set_name} do not come from the current adapter of the run; run main_answers for it again")
    return pd.DataFrame(read_jsonl(path, owner="answers"), columns=ANSWER_COLUMNS)


def main_answers(cfg_path: str, label: str, further: bool = False, new_externals: bool = False, extra: bool = False) -> None:
    from config.serde import read_config
    from inference.tasks import extra_tasks, task_questions, task_units
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    kind = model_label_kind(cfg, label)
    if extra:
        setting = (kind["plan"] or {}).get("setting")
        if setting not in extra_tasks(cfg):
            raise ValueError(f"{label} is no run of a setting of answers.extra_tasks")
        units = task_units(cfg, False, only=extra_tasks(cfg)[setting])
    else:
        units = task_units(cfg, further, new_externals)
    from Inference.hub_utils import prepare_hub
    prepare_hub(float(cfg["hub"]["timeout_s"]))
    adapter = _adapter_identity(cfg, kind["run"])
    state: Dict = {}

    def model():
        if "model" not in state:
            from Inference.gpu_utils import gpu_device
            state["model"] = Answerer(cfg, label, gpu_device(cfg, f"answers {label}"))
        return state["model"]

    attempts, skipped = [], []
    for task, set_name in units:
        tag = f"answers__{label}__{task}__{set_name}"

        def attempt(wait, task=task, set_name=set_name, tag=tag):
            questions = task_questions(full, task, set_name)
            params = _answer_params(cfg, label, kind, adapter, task, set_name, questions)
            stamp = {"unit": hashlib.blake2b(json.dumps(params, sort_keys=True, default=str).encode("utf-8"), digest_size=16).hexdigest()}
            path = answers_jsonl(cfg, label, task, set_name)
            return run_build_unit(cfg, tag, path, params, lambda: os.path.exists(path), lambda: _answer_unit(full, state, model, label, task, set_name, questions, stamp),
                                  wait=wait)
        attempts.append((tag, attempt))
    from data_loader.dev_sets import _skipping
    try:
        run_build_units([(tag, _skipping(a, tag, skipped)) for tag, a in attempts], f"[answers] {label}")
    finally:
        if "model" in state:
            state.pop("model").release()
        if "extractor" in state:
            state.pop("extractor").release()
            purge_tensor_cache(model_meta(cfg, kind["backbone"])["repo"], vision_cache_dir(cfg), bool(cfg["features"]["purge_hf_cache_after_use"]))
    if skipped:
        raise MissingInput(f"{label}: {len(skipped)} answer unit(s) wait for their inputs, first {skipped[0]}")
