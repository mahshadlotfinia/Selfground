"""
Inference/engine.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import gc
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from Inference.hub_utils import gated_refusal, hub_load
from Inference.resume_utils import MissingInput
from models.panel import hub_token
from models.vision_tokens import QWEN, linear_patch_embedding


FULL_LOAD_TIMEOUT_S = 1800.0


def template_kwargs(cfg: Dict, model: str) -> Dict:
    for name, kwargs in cfg["inference"]["template_kwargs"]:
        if name == model:
            return dict(kwargs)
    return {}


def answer_token_ids(tokenizer, pcfg: Dict) -> Tuple[List[int], List[int]]:
    out = []
    for key in ("yes_tokens", "no_tokens"):
        ids = []
        for text in pcfg[key]:
            enc = tokenizer.encode(str(text), add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(int(enc[0]))
        if not ids:
            raise ValueError(f"no string of parser.{key} is a single token of this tokenizer")
        out.append(ids)
    if set(out[0]) & set(out[1]):
        raise ValueError("a token id is both a Yes and a No token")
    return out[0], out[1]


def question_text(cfg: Dict, wording: Dict, request: str = "word", text_before: str = "") -> str:
    p = cfg["prompts"]
    stem = dict((str(k), str(v)) for k, v in p["stems"])[wording["template"]].format(display=wording["display"], noun=wording["noun"])
    instruction = p["answer_instruction"] if request == "word" else p["sentence_instruction"]
    return " ".join(x for x in (text_before, stem, instruction) if x)


def target_sentence(cfg: Dict, wording: Dict, yes: bool) -> str:
    return cfg["prompts"]["yes_sentence" if yes else "no_sentence"].format(display=wording["display"], noun=wording["noun"])


def referral_text(cfg: Dict, display: str) -> str:
    return cfg["prompts"]["referral"].format(display=display)


class Backbone:

    def __init__(self, cfg: Dict, meta: Dict, device: str, local: bool = False):
        import torch
        from Inference.gpu_utils import hide_broken_torchaudio
        hide_broken_torchaudio()
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.meta, self.device, self.family = meta, device, meta["family"]
        self.kwargs = template_kwargs(cfg, meta["model"])
        repo, revision = meta["repo"], meta.get("revision")
        prepo, prev = (meta["processor"].rsplit("@", 1) + [None])[:2] if "@" in meta["processor"] else (meta["processor"], None)
        token = None if local else hub_token(cfg)
        try:
            self.processor = hub_load(lambda only: AutoProcessor.from_pretrained(prepo, revision=prev, token=token, local_files_only=only or local))
            model, info = hub_load(lambda only: AutoModelForImageTextToText.from_pretrained(repo, revision=revision, token=token, dtype=torch.bfloat16,
                                                                                            local_files_only=only or local, output_loading_info=True),
                                   cache_timeout_s=FULL_LOAD_TIMEOUT_S)
        except MissingInput:
            raise
        except Exception as e:
            if gated_refusal(e):
                raise MissingInput(f"{meta['model']}: the token of config.yaml has no access to {repo} ({type(e).__name__})") from e
            raise
        bad = list(info.get("missing_keys") or []) + list(info.get("mismatched_keys") or [])
        if bad:
            raise RuntimeError(f"{meta['model']}: {len(bad)} weights were not in the checkpoint (first {bad[:3]}); refusing random weights")
        try:
            self.model = model.to(device).eval()
        except torch.cuda.OutOfMemoryError as e:
            from Inference.gpu_utils import GPUTooSmall
            free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
            raise GPUTooSmall(f"{meta['model']}: the weights do not fit this card ({free / 1024 ** 3:.1f} of {total / 1024 ** 3:.1f} GiB free), so a job on a card "
                              f"with more memory runs this unit") from e
        if self.family in QWEN:
            linear_patch_embedding(self.model.model.visual.patch_embed)
        self.processor.tokenizer.padding_side = "left"
        self.yes_ids, self.no_ids = answer_token_ids(self.processor.tokenizer, cfg["parser"])
        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        self.softcap = getattr(text_cfg, "final_logit_softcapping", None)

    def inputs(self, images: Sequence, texts: Sequence[str], extra: Optional[Dict] = None):
        import torch
        conversations = [[{"role": "user", "content": ([{"type": "image", "image": im}] if im is not None else []) + [{"type": "text", "text": tx}]}]
                         for im, tx in zip(images, texts)]
        image_kwargs = (self.meta.get("processor_kwargs") or {}) if any(im is not None for im in images) else {}
        kwargs = {"padding": True, **image_kwargs, **(extra or {})}
        batch = self.processor.apply_chat_template(conversations, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
                                                   processor_kwargs=kwargs, **self.kwargs)
        return batch.to(self.device, dtype=torch.bfloat16)

    def logits_last(self, batch):
        import torch
        hidden = self.model.model(**batch, use_cache=False).last_hidden_state[:, -1]
        logits = self.model.lm_head(hidden).float()
        if self.softcap:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits

    def p_yes_logits(self, logits):
        import torch
        logp = torch.log_softmax(logits.float(), dim=-1)
        return torch.sigmoid(torch.logsumexp(logp[:, self.yes_ids], dim=-1) - torch.logsumexp(logp[:, self.no_ids], dim=-1))

    def p_yes(self, images: Sequence, texts: Sequence[str]) -> np.ndarray:
        import torch
        with torch.inference_mode():
            return self.p_yes_logits(self.logits_last(self.inputs(images, texts))).cpu().numpy().astype(np.float64)

    def greedy(self, images: Sequence, texts: Sequence[str], max_new_tokens: int) -> List[List[int]]:
        import torch
        batch = self.inputs(images, texts)
        tok = self.processor.tokenizer
        eos = self.model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
        stops.discard(None)
        with torch.inference_mode():
            out = self.model.generate(**batch, max_new_tokens=int(max_new_tokens), do_sample=False, temperature=None, top_p=None, top_k=None,
                                      pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        result = []
        for row in out[:, batch["input_ids"].shape[1]:].tolist():
            ids = []
            for t in row:
                ids.append(int(t))
                if t in stops:
                    break
            result.append(ids)
        return result

    def prompt_length(self, image, text: str) -> int:
        return int(self.inputs([image], [text])["input_ids"].shape[1])

    def release(self) -> None:
        for name in ("model", "processor"):
            if hasattr(self, name):
                delattr(self, name)
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
