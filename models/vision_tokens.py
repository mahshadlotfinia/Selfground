"""
models/vision_tokens.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import gc
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from Inference.hub_utils import file_tensors, gated_refusal, hub_load
from Inference.resume_utils import MissingInput
from models.panel import hub_token, load_repo, model_entry, read_facts, vision_prefixes


QWEN = ("qwen3_vl", "qwen3_5")
SHELLS = {"internvl": "InternVLModel", "gemma3": "Gemma3Model", "mistral3": "Mistral3Model"}
VISION_KEYS = {"internvl": ("pixel_values",), "gemma3": ("pixel_values",), "mistral3": ("pixel_values", "image_sizes")}
VISION_KEYS.update({f: ("pixel_values", "image_grid_thw") for f in QWEN})
PROMPT = "Describe this image."


def _module_of(prefix: str) -> str:
    return (prefix[len("model."):] if prefix.startswith("model.") else prefix).rstrip(".")


def release_config(repo: str, revision: str, token: Optional[str]) -> Dict:
    from huggingface_hub import hf_hub_download
    path = hub_load(lambda local: hf_hub_download(repo, "config.json", revision=revision, token=token, local_files_only=local))
    with open(path) as fh:
        return json.load(fh)


def declared_width(family: str, release: Dict) -> int:
    vision, text = release.get("vision_config") or {}, release.get("text_config") or {}
    if family == "qwen3_vl":
        return int(vision["out_hidden_size"]) * (1 + len(vision.get("deepstack_visual_indexes") or []))
    if family in QWEN:
        return int(vision["out_hidden_size"])
    return int(text["hidden_size"])


def vision_cache_dir(cfg: Dict) -> str:
    return os.path.join(cfg["outputs"]["models_dir"], "vision_cache")


def processor_kwargs(cfg: Dict, family: str) -> Dict:
    for fam, kwargs in cfg["features"]["processor_kwargs"]:
        if fam == family:
            return dict(kwargs)
    return {}


def model_meta(cfg: Dict, name: str) -> Dict:
    entry = model_entry(cfg, name)
    facts = read_facts(cfg)
    row = facts[facts["model"] == name].iloc[0]
    repo, family = load_repo(entry), str(entry["family"])
    if row["load_access"] == "refused":
        raise MissingInput(f"{name}: the token of config.yaml has no access to {repo}; accept its terms on Hugging Face with the account of hf_token and run "
                           f"main_model_facts again")
    shards = json.loads(row["load_vision_shards"] or "[]")
    if not shards:
        raise ValueError(f"{name}: no tensor with a vision prefix of the family {family} in {repo}")
    revision = str(row["load_revision"])
    try:
        release = release_config(repo, revision, hub_token(cfg))
    except OSError as e:
        raise MissingInput(f"{name}: the configuration of {repo} could not be read ({type(e).__name__}: {e})") from e
    return {"model": name, "family": family, "repo": repo, "revision": revision, "shards": shards,
            "processor": f"{repo}@{revision}",
            "processor_kwargs": processor_kwargs(cfg, family), "width": declared_width(family, release)}


def linear_patch_embedding(patch_embed) -> None:
    import torch.nn.functional as F
    proj = patch_embed.proj
    if tuple(proj.kernel_size) != tuple(proj.stride) or any(int(p) for p in proj.padding):
        raise ValueError(f"the patch convolution has kernel {proj.kernel_size} and stride {proj.stride}, so it is not one linear map per patch")

    def forward(hidden_states):
        weight = proj.weight.reshape(proj.out_channels, -1)
        return F.linear(hidden_states.reshape(-1, weight.shape[1]).to(weight.dtype), weight, proj.bias)
    patch_embed.forward = forward


class VisionTokens:

    def __init__(self, cfg: Dict, meta: Dict, device: str):
        from Inference.gpu_utils import hide_broken_torchaudio
        hide_broken_torchaudio()
        self.meta, self.family, self.device = meta, meta["family"], device
        self.repo, self.revision = meta["repo"], meta["revision"]
        self.width, self.width_checked = int(meta["width"]), False
        self.cache_dir = vision_cache_dir(cfg)
        token = hub_token(cfg)
        try:
            self.release_json = release_config(self.repo, self.revision, token)
            self._load_processor(token)
            self._build(self._tensors(meta["shards"], vision_prefixes(cfg, self.family), token), token)
        except MissingInput:
            raise
        except Exception as e:
            if gated_refusal(e):
                raise MissingInput(f"{meta['model']}: the token of config.yaml has no access to {self.repo} ({type(e).__name__})") from e
            raise

    def _load_processor(self, token: Optional[str]) -> None:
        from transformers import AutoProcessor
        repo, revision = self.meta["processor"].rsplit("@", 1)
        self.processor = hub_load(lambda local: AutoProcessor.from_pretrained(repo, revision=revision, token=token, local_files_only=local))
        token_id = getattr(self.processor, "image_token_id", None)
        self.image_token_id = token_id if token_id is not None else self.processor.tokenizer.convert_tokens_to_ids(self.processor.image_token)

    def _tensors(self, shards: List[str], prefixes: List[str], token: Optional[str]) -> Dict[str, Dict]:
        order = sorted(prefixes, key=len, reverse=True)
        out: Dict[str, Dict] = {}
        for shard in shards:
            for key, value in file_tensors(self.repo, self.revision, shard, lambda k: k.startswith(tuple(order)), token, self.cache_dir).items():
                prefix = next(p for p in order if key.startswith(p))
                out.setdefault(_module_of(prefix), {})[key[len(prefix):]] = value
        if not out:
            raise ValueError(f"{self.meta['model']}: the shards {shards} hold no tensor with the prefixes {prefixes}")
        return out

    def _place(self, name: str, module, state: Dict):
        import torch
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import PrefixChange
        from transformers.modeling_utils import PreTrainedModel
        if isinstance(module, PreTrainedModel):
            for rule in get_model_conversion_mapping(module, add_legacy=False):
                if not (isinstance(rule, PrefixChange) and rule.prefix_to_remove and not rule.model_prefix):
                    raise ValueError(f"{self.meta['model']}: the {name} class {type(module).__name__} renames checkpoint keys by a {type(rule).__name__} rule, which "
                                     f"this loader does not apply")
                prefix = rule.prefix_to_remove + "."
                state = {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in state.items()}
        result = module.load_state_dict(state, strict=False)
        missing = list(result.missing_keys)
        if missing or result.unexpected_keys:
            raise RuntimeError(f"{self.meta['model']}: the {name} tensors do not match the module ({len(missing)} missing, first {missing[:3]}; "
                               f"{len(result.unexpected_keys)} unexpected, first {result.unexpected_keys[:3]}); refusing random weights")
        return module.to(self.device, dtype=torch.bfloat16).eval()

    def _build(self, tensors: Dict[str, Dict], token: Optional[str]) -> None:
        if self.family in QWEN:
            self.visual = self._place("visual", self._qwen_visual(token), tensors.get("visual", {}))
            linear_patch_embedding(self.visual.patch_embed)
        else:
            self._build_shell(tensors, token)

    def _qwen_visual(self, token: Optional[str]):
        import torch
        from transformers import AutoConfig, AutoModel
        config = hub_load(lambda local: AutoConfig.from_pretrained(self.repo, revision=self.revision, token=token, local_files_only=local))
        return AutoModel.from_config(config.vision_config, dtype=torch.bfloat16)

    def _build_shell(self, tensors: Dict[str, Dict], token: Optional[str]) -> None:
        import torch
        import transformers
        from transformers import AutoConfig, AutoModel
        from transformers import initialization as init
        from transformers.modeling_utils import local_torch_dtype
        bf16 = torch.bfloat16
        config = hub_load(lambda local: AutoConfig.from_pretrained(self.repo, revision=self.revision, token=token, local_files_only=local))
        with torch.device("meta"), init.meta_device_safe_creation_ops(), init.no_init_weights(), local_torch_dtype(bf16):
            shell = getattr(transformers, SHELLS[self.family])(config)
        shell.vision_tower = self._place("vision_tower", AutoModel.from_config(config.vision_config, dtype=bf16), tensors.get("vision_tower", {}))
        name = "multi_modal_projector"
        with local_torch_dtype(bf16):
            head = type(shell.multi_modal_projector)(config)
        setattr(shell, name, self._place(name, head, tensors.get(name, {})))
        self.shell = shell


    @staticmethod
    def _conversation(image) -> List[Dict]:
        item = [{"type": "image", "image": image}] if image is not None else []
        return [{"role": "user", "content": item + [{"type": "text", "text": PROMPT}]}]

    def _template(self, images: List, with_image: bool):
        conversations = [self._conversation(im if with_image else None) for im in images]
        kwargs = {"padding": True, **self.meta["processor_kwargs"]} if with_image else {"padding": True}
        return self.processor.apply_chat_template(conversations, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
                                                  processor_kwargs=kwargs)

    def template_delta(self, image) -> int:
        return int(self._template([image], True)["input_ids"].shape[1] - self._template([image], False)["input_ids"].shape[1])

    def _hf_tokens(self, images: List) -> Tuple[List, List[int]]:
        import torch
        batch = self._template(images, True)
        counts = (batch["input_ids"] == self.image_token_id).sum(dim=1).tolist()
        inputs = {k: batch[k] for k in VISION_KEYS[self.family] if k in batch}
        inputs = {k: v.to(self.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(self.device) for k, v in inputs.items()}
        if self.family in QWEN:
            out = self.visual(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"])
            return [out.pooler_output] + list(getattr(out, "deepstack_features", None) or []), counts
        pooled = self.shell.get_image_features(**inputs, return_dict=True).pooler_output
        pooled = torch.cat(list(pooled), dim=0) if isinstance(pooled, (list, tuple)) else pooled
        return [pooled.reshape(-1, pooled.shape[-1])], counts


    def encode(self, images: List) -> Tuple[np.ndarray, np.ndarray]:
        import torch
        with torch.inference_mode():
            levels, counts = self._hf_tokens(images)
            parts = []
            for flat in levels:
                if flat.shape[0] != sum(counts):
                    raise RuntimeError(f"{self.meta['model']}: the vision path gave {flat.shape[0]} image tokens for {sum(counts)} placeholders of the prompt")
                parts.append(torch.stack([t.float().mean(dim=0) for t in torch.split(flat, counts)]))
            feats = torch.cat(parts, dim=1).cpu().numpy().astype(np.float32)
        if not self.width_checked:
            if feats.shape[1] != self.width:
                raise RuntimeError(f"{self.meta['model']}: the features are {feats.shape[1]} wide while the release's configuration gives {self.width}")
            self.width_checked = True
        return feats, np.asarray(counts, dtype=np.int32)

    def release(self) -> None:
        for name in ("visual", "shell", "processor"):
            if hasattr(self, name):
                delattr(self, name)
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
