"""
training/train.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data_loader.dev_renders import read_dev_renders
from data_loader.sets import dev_datasets, taught_on
from Inference.answers import finding_wording, read_dev_answers
from Inference.resume_utils import MissingInput, append_status, check_build_params, digest_file, read_build_params, run_build_unit, run_build_units, status_path, write_json_atomic
from training.runs import parse_run, run_dir, setting_spec
from training.teacher import items_csv, read_teacher


PROJECT = "Selfground"
VERSION = 1
STAGE = "train"
EVIDENCE_TEXT = " evidence"
EVIDENCE_LEAD = "Scores:"


def evidence_prefix(n_tokens: int) -> str:
    return EVIDENCE_LEAD + EVIDENCE_TEXT * int(n_tokens) + " "


def lora_targets(model) -> List[str]:
    import torch
    lm = model.model.language_model
    prefix = next(n for n, m in model.named_modules() if m is lm)
    names = [f"{prefix}.{n}" for n, m in lm.named_modules() if isinstance(m, torch.nn.Linear)]
    if not names:
        raise RuntimeError("the language model has no linear layer to adapt")
    return names


def trainable_census(model) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            part = "language_model" if ".language_model." in n and "lora_" in n else ("evidence" if n.startswith("evidence") else n.split(".")[0])
            out[part] = out.get(part, 0) + p.numel()
    bad = [k for k in out if k not in ("language_model", "evidence")]
    if bad:
        raise RuntimeError(f"trainable parameters outside the language model's adapters: {bad}")
    return out


class EvidenceTokens:

    def __init__(self, model, n_scores: int, n_tokens: int, token_id: int, seed: int):
        import torch
        hidden = model.get_input_embeddings().weight.shape[1]
        g = torch.Generator().manual_seed(int(seed))
        self.map = torch.nn.Linear(n_scores, n_tokens * hidden).to(model.device, dtype=torch.float32)
        with torch.no_grad():
            self.map.weight.copy_(torch.randn(self.map.weight.shape, generator=g) * 0.01)
            self.map.bias.zero_()
        self.n_tokens, self.hidden, self.token_id, self.scores, self.input_ids = n_tokens, hidden, int(token_id), None, None
        self.handle = model.get_input_embeddings().register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        if self.scores is None:
            return output
        ids = args[0]
        mask = ids == self.token_id
        if int(mask.sum()) != ids.shape[0] * self.n_tokens:
            raise RuntimeError(f"the prompts carry {int(mask.sum())} evidence tokens for {ids.shape[0]} items of {self.n_tokens} each")
        vectors = self.map(self.scores.float()).view(ids.shape[0] * self.n_tokens, self.hidden)
        out = output.clone()
        out[mask] = vectors.to(out.dtype)
        return out


class Trainer:

    def __init__(self, cfg: Dict, run_id: str, backbone, items: pd.DataFrame, describe: Dict[str, np.ndarray], paths: Dict[str, str], evidence: Optional[Dict],
                 seed: int, lr: float, keep: bool):
        import torch
        from peft import LoraConfig, get_peft_model
        t = cfg["training"]
        self.cfg, self.run_id, self.bb, self.items, self.describe, self.paths = cfg, run_id, backbone, items.reset_index(drop=True), describe, paths
        self.seed, self.keep = int(seed), bool(keep)
        self.tok = backbone.processor.tokenizer
        self.wording = {}
        torch.manual_seed(int(seed))
        model = backbone.model
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
        self.model = get_peft_model(model, LoraConfig(r=int(t["lora_r"]), lora_alpha=int(t["lora_alpha"]), lora_dropout=float(t["lora_dropout"]),
                                                      target_modules=lora_targets(model), bias="none"))
        self.evidence = None
        params = [p for p in self.model.parameters() if p.requires_grad]
        if evidence is not None:
            ids = self.tok.encode(EVIDENCE_TEXT, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"the evidence text {EVIDENCE_TEXT!r} is {len(ids)} tokens of this tokenizer")
            self.evidence = EvidenceTokens(self.model, evidence["n_scores"], int(t["evidence_tokens"]), ids[0], seed)
            self.evidence_scores = evidence["scores"]
            params += list(self.evidence.map.parameters())
        lowp = sorted({str(p.dtype) for p in params if p.dtype != torch.float32})
        if lowp:
            raise RuntimeError(f"{run_id}: trainable parameters in {lowp}; every trained weight and its optimizer states stay in fp32 over the bf16 base")
        census = trainable_census(self.model)
        if self.evidence is not None:
            census["evidence"] = sum(p.numel() for p in self.evidence.map.parameters())
        self.batch = int(t["batch_size"])
        self.steps = int(np.ceil(len(self.items) / self.batch)) * int(t["epochs"])
        self.optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(t["weight_decay"]))
        from transformers import get_cosine_schedule_with_warmup
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, int(np.ceil(float(t["warmup_share"]) * self.steps)), self.steps)
        self.step, self.piece_state, self.losses = 0, {}, []
        self.seconds_before, self._started = 0.0, None

    def _text(self, row) -> str:
        from Inference.engine import question_text, referral_text
        w = self._wording(row["modality"], row["finding"])
        before = {"none": "", "same": referral_text(self.cfg, w["display"])}.get(row["text"]) if row["text"] != "other" else \
            referral_text(self.cfg, self._wording(row["modality"], row["other_finding"])["display"])
        text = question_text(self.cfg, w, request=row["request"], text_before=before)
        if self.evidence is not None:
            text = evidence_prefix(self.evidence.n_tokens) + text
        return text

    def _wording(self, modality: str, finding: str) -> Dict:
        if (modality, finding) not in self.wording:
            self.wording[(modality, finding)] = finding_wording(self.cfg, modality, finding)
        return self.wording[(modality, finding)]

    def _sequences(self, rows: List, texts: List[str], responses: List[List[int]]):
        import torch
        from PIL import Image
        images = [Image.open(self.paths[r["case_id"]]).convert("RGB") for r in rows]
        batch = self.bb.inputs(images, texts)
        L, R = batch["input_ids"].shape[1], max([len(x) for x in responses] + [0])
        ids = torch.full((len(rows), L + R), self.tok.pad_token_id if self.tok.pad_token_id is not None else 0, dtype=batch["input_ids"].dtype, device=self.bb.device)
        ids[:, :L] = batch["input_ids"]
        mask = torch.zeros_like(ids)
        mask[:, :L] = batch["attention_mask"]
        for i, resp in enumerate(responses):
            if resp:
                ids[i, L:L + len(resp)] = torch.tensor(resp, device=self.bb.device)
                mask[i, L:L + len(resp)] = 1
        batch["input_ids"], batch["attention_mask"] = ids, mask
        for key in ("mm_token_type_ids", "token_type_ids"):
            if key in batch:
                extra = torch.zeros((len(rows), R), dtype=batch[key].dtype, device=self.bb.device)
                batch[key] = torch.cat([batch[key], extra], dim=1)
        return batch, L

    def _logits_at(self, batch, positions: List[List[int]]):
        import torch
        hidden = self.model.base_model.model.model(**batch, use_cache=False).last_hidden_state
        rows = torch.tensor([i for i, ps in enumerate(positions) for _ in ps], device=hidden.device)
        cols = torch.tensor([p for ps in positions for p in ps], device=hidden.device)
        logits = self.model.base_model.model.lm_head(hidden[rows, cols]).float()
        softcap = self.bb.softcap
        return softcap * torch.tanh(logits / softcap) if softcap else logits

    def _answer_loss(self, rows: List):
        import torch
        from Inference.engine import target_sentence
        texts, responses = [self._text(r) for r in rows], []
        for r in rows:
            if r["request"] == "sentence":
                resp = self.tok.encode(target_sentence(self.cfg, self._wording(r["modality"], r["finding"]), float(r["target"]) >= 0.5), add_special_tokens=False)
                if resp[0] not in (self.bb.yes_ids if float(r["target"]) >= 0.5 else self.bb.no_ids):
                    raise ValueError(f"the target sentence of {r['finding']} does not start with a Yes or No token of this tokenizer")
                responses.append(resp)
            else:
                responses.append([])
        if self.evidence is not None:
            self.evidence.scores = torch.tensor(np.stack([self.evidence_scores[r["case_id"]] for r in rows]), device=self.bb.device)
        batch, L = self._sequences(rows, texts, responses)
        positions = [[L - 1] + [L + k for k in range(len(resp) - 1)] for resp in responses]
        logits = self._logits_at(batch, positions)
        logp = torch.log_softmax(logits, dim=-1)
        losses, k = [], 0
        for r, resp in zip(rows, responses):
            t = float(r["target"])
            ly, ln = torch.logsumexp(logp[k, self.bb.yes_ids], dim=0), torch.logsumexp(logp[k, self.bb.no_ids], dim=0)
            loss = -(t * ly + (1.0 - t) * ln)
            if len(resp) > 1:
                rest = torch.tensor(resp[1:], device=logp.device)
                loss = loss - logp[k + 1:k + len(resp), :].gather(1, rest[:, None]).mean()
            losses.append(loss)
            k += len(positions[len(losses) - 1])
        if self.evidence is not None:
            self.evidence.scores = None
        return torch.stack(losses)

    def _keep_loss(self, rows: List):
        import torch
        noun = {r["case_id"]: self._wording(r["modality"], r["finding"])["noun"] for r in rows}
        texts = [self.cfg["prompts"]["describe"].format(noun=noun[r["case_id"]]) for r in rows]
        responses = [[int(x) for x in self.describe[r["case_id"]] if x >= 0] for r in rows]
        if any(not resp for resp in responses):
            raise ValueError("a frozen describe answer has no token")
        batch, L = self._sequences(rows, texts, responses)
        positions = [[L - 1 + k for k in range(len(resp))] for resp in responses]
        trained = torch.log_softmax(self._logits_at(batch, positions), dim=-1)
        with torch.no_grad(), self.model.disable_adapter():
            frozen = torch.log_softmax(self._logits_at(batch, positions), dim=-1)
        kl = (frozen.exp() * (frozen - trained)).sum(dim=-1)
        out, k = [], 0
        for ps in positions:
            out.append(kl[k:k + len(ps)].mean())
            k += len(ps)
        return torch.stack(out)

    def order(self, epoch: int) -> np.ndarray:
        return np.random.default_rng([self.seed, int(epoch)]).permutation(len(self.items))

    def step_loss(self, idx: np.ndarray, keep_weight: float, a: int, b: int):
        rows = [self.items.iloc[int(i)] for i in idx[a:b]]
        loss = self._answer_loss(rows).sum()
        n_describe = int(self.items.loc[idx, "describe"].astype(bool).sum())
        describe = [r for r in rows if bool(r["describe"])]
        if describe and keep_weight > 0:
            loss = loss + keep_weight * self._keep_loss(describe).sum() * (len(idx) / n_describe)
        return loss / (b - a)

    def train(self, resume_path: str, recipe: Dict, stop_after: Optional[int] = None) -> None:
        import torch
        from Inference.gpu_utils import backward_in_pieces
        from tqdm import tqdm
        t = self.cfg["training"]
        self._resume(resume_path, recipe)
        self._started = time.time()
        per_epoch = int(np.ceil(len(self.items) / self.batch))
        bar = tqdm(total=self.steps, initial=self.step, desc=f"[{STAGE}] {self.run_id}", unit="step")
        while self.step < self.steps:
            epoch, k = divmod(self.step, per_epoch)
            idx = self.order(epoch)[k * self.batch:(k + 1) * self.batch]
            self.model.train()
            loss = backward_in_pieces(lambda a, b: self.step_loss(idx, float(t["keep_weight"]) if self.keep else 0.0, a, b), len(idx),
                                      lambda: self.optimizer.zero_grad(set_to_none=True), self.piece_state, f"{STAGE} {self.run_id}")
            torch.nn.utils.clip_grad_norm_([p for g in self.optimizer.param_groups for p in g["params"]], float(t["grad_clip"]))
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.step += 1
            self.losses.append(float(loss))
            bar.update(1)
            bar.set_postfix(loss=f"{np.mean(self.losses[-20:]):.4f}")
            if self.step % int(t["save_every"]) == 0 or self.step == self.steps or (stop_after is not None and self.step >= stop_after):
                self._save(resume_path, recipe)
            if stop_after is not None and self.step >= stop_after:
                break
        bar.close()

    def _state(self) -> Dict:
        import torch
        from peft import get_peft_model_state_dict
        state = {"adapter": get_peft_model_state_dict(self.model), "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                 "step": self.step, "losses": self.losses, "piece": dict(self.piece_state), "cpu_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], "seconds": self.elapsed()}
        if self.evidence is not None:
            state["evidence"] = self.evidence.map.state_dict()
        return state

    def _save(self, path: str, recipe: Dict) -> None:
        import torch
        tmp = f"{path}.{os.getpid()}.tmp"
        torch.save({**self._state(), "recipe": recipe}, tmp)
        os.replace(tmp, path)

    def _resume(self, path: str, recipe: Dict) -> None:
        import torch
        from peft import set_peft_model_state_dict
        if not os.path.exists(path):
            return
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("recipe") != recipe:
            os.remove(path)
            return
        missing = [k for k in ("adapter", "optimizer", "scheduler", "step", "cpu_rng") if k not in state] + (["evidence"] if self.evidence is not None and "evidence" not in state else [])
        if missing:
            raise RuntimeError(f"{path} lacks {missing}; delete it to start the run again")
        set_peft_model_state_dict(self.model, state["adapter"])
        if self.evidence is not None:
            self.evidence.map.load_state_dict(state["evidence"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step, self.losses, self.piece_state = int(state["step"]), list(state["losses"]), dict(state["piece"])
        self.seconds_before = float(state.get("seconds", 0.0))
        torch.set_rng_state(state["cpu_rng"])
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    def elapsed(self) -> float:
        return self.seconds_before + (time.time() - self._started if self._started is not None else 0.0)

    def finish(self, out: str) -> Dict:
        import torch
        adapter = os.path.join(out, "adapter")
        self.model.save_pretrained(adapter)
        files = {"adapter": digest_file(os.path.join(adapter, "adapter_model.safetensors"))}
        if self.evidence is not None:
            torch.save(self.evidence.map.state_dict(), os.path.join(out, "evidence.pt"))
            files["evidence"] = digest_file(os.path.join(out, "evidence.pt"))
        return {"run": self.run_id, "steps": self.steps, "items": len(self.items), "final_loss": float(np.mean(self.losses[-50:])) if self.losses else None, **files}


def gpu_name(device) -> str:
    import torch
    return torch.cuda.get_device_name(device) if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu"


def evidence_inputs(cfg: Dict, backbone: str, seed: int, case_ids: List[str]) -> Dict:
    from training.teacher import _features
    teacher = read_teacher(cfg, backbone, "main", "fused", seed)
    order = [f for d in dev_datasets(cfg) for _, f, _ in taught_on(cfg, d)]
    scores: Dict[str, np.ndarray] = {}
    wanted = set(case_ids)
    for d in dev_datasets(cfg):
        feats, row = _features(cfg, backbone, d)
        mu, sd = teacher[f"{d}__mu"].astype(np.float64), teacher[f"{d}__sd"].astype(np.float64)
        for c in [c for c in row if c in wanted]:
            v = np.zeros(len(order), dtype=np.float32)
            z = (feats[row[c]] - mu) / sd
            for _, f, _ in taught_on(cfg, d):
                if f"{d}__{f}__w" in teacher:
                    v[order.index(f)] = float(z @ teacher[f"{d}__{f}__w"].astype(np.float64) + float(teacher[f"{d}__{f}__b"]))
            scores[c] = v
    return {"n_scores": len(order), "scores": scores}


def recipe_of(cfg: Dict, run_id: str, plan: Dict, items_record: Optional[Dict]) -> Dict:
    recipe = {"version": VERSION, "run": run_id, "plan": plan, "training": {k: v for k, v in cfg["training"].items() if k not in ("save_every",)},
              "items": hashlib.blake2b(json.dumps(items_record, sort_keys=True, default=str).encode("utf-8"), digest_size=16).hexdigest()}
    if plan.get("evidence"):
        recipe["evidence_prefix"] = evidence_prefix(cfg["training"]["evidence_tokens"])
    return recipe


def main_train_run(cfg_path: str, run_id: str, stop_after: Optional[int] = None) -> None:
    from config.serde import read_config
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    from Inference.hub_utils import prepare_hub
    prepare_hub(float(cfg["hub"]["timeout_s"]))
    backbone, setting, seed = parse_run(cfg, run_id)
    plan = setting_spec(cfg, setting)
    out = run_dir(cfg, run_id)
    done, resume = os.path.join(out, "done.flag"), os.path.join(out, "resume.pt")
    items_record = read_build_params(items_csv(cfg, run_id))
    if items_record is None:
        raise MissingInput(f"{run_id}: no item list; run main_teachers_sweep")
    recipe = recipe_of(cfg, run_id, plan, items_record)

    def valid() -> bool:
        try:
            with open(done) as fh:
                record = json.load(fh)
            return record.get("adapter") == digest_file(os.path.join(out, "adapter", "adapter_model.safetensors"))
        except (OSError, ValueError):
            return False

    def build() -> None:
        from Inference.gpu_utils import gpu_device
        from Inference.engine import Backbone
        from models.vision_tokens import model_meta
        items = pd.read_csv(items_csv(cfg, run_id), low_memory=False, keep_default_na=False, dtype={"case_id": str, "finding": str, "other_finding": str})
        items["describe"] = items["describe"].astype(str).str.lower() == "true"
        paths, describe = {}, {}
        for d in sorted(set(items["dataset"])):
            table = read_dev_renders(full, d)
            paths.update({c: os.path.join(full["outputs_root"], p) for c, p in zip(table["case_id"], table["path"])})
            ans = read_dev_answers(cfg, backbone, d)
            describe.update({str(c): ans["describe"][i] for i, c in enumerate(ans["case_ids"])})
        absent = sorted(set(items["case_id"]) - set(paths))
        if absent:
            raise MissingInput(f"{run_id}: {len(absent)} item images have no render, first {absent[0]}")
        meta = model_meta(cfg, backbone)
        evidence = evidence_inputs(cfg, backbone, seed, sorted(set(items["case_id"]))) if plan["evidence"] else None
        os.makedirs(out, exist_ok=True)
        bb = Backbone(cfg, meta, gpu_device(cfg, f"{STAGE} {run_id}"))
        try:
            trainer = Trainer(cfg, run_id, bb, items, describe, paths, evidence, seed, plan["lr"], plan["keep"])
            started = time.time()
            trainer.train(resume, recipe, stop_after=stop_after)
            if trainer.step < trainer.steps:
                raise MissingInput(f"{run_id}: stopped at step {trainer.step} of {trainer.steps} as asked; run it again to finish")
            record = trainer.finish(out)
            total = trainer.elapsed() if hasattr(trainer, "elapsed") else None
            write_json_atomic(done, {**record, "recipe": recipe, "train_seconds_this_job": round(time.time() - started, 1),
                                     "train_seconds": round(total, 1) if total is not None else None, "device": str(bb.device), "gpu": gpu_name(bb.device)})
            append_status(status_path(cfg, STAGE), f"{run_id}: {trainer.steps} steps over {len(items)} items, final loss {record['final_loss']}")
        finally:
            bb.release()

    tag = f"{STAGE}_{run_id}"
    params = {"stage": STAGE, "recipe": recipe}
    run_build_units([(tag, lambda wait: run_build_unit(cfg, tag, done, params, valid, build, wait=wait))], f"[{STAGE}] {run_id}")
    if os.path.exists(resume) and valid() and read_build_params(done) is not None and check_build_params(done, params, owner=tag):
        os.remove(resume)
