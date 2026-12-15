"""
Inference/gpu_utils.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import gc
import os
from typing import Callable, Dict, List

from Inference.resume_utils import MissingInput


_TORCHAUDIO_CHECKED = [False]


def hide_broken_torchaudio() -> None:
    import importlib.util
    import sys
    if _TORCHAUDIO_CHECKED[0]:
        return
    _TORCHAUDIO_CHECKED[0] = True
    if "torchaudio" in sys.modules or importlib.util.find_spec("torchaudio") is None:
        return
    try:
        importlib.import_module("torchaudio")
    except (OSError, ImportError, RuntimeError):
        for name in [n for n in sys.modules if n == "torchaudio" or n.startswith("torchaudio.")]:
            del sys.modules[name]
        sys.modules["torchaudio"] = None


class GPUTooSmall(MissingInput):
    pass


def gpu_device(cfg: Dict, owner: str) -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if bool(cfg.get("compute", {}).get("allow_cpu", False)):
        return "cpu"
    node = os.environ.get("SLURMD_NODENAME") or os.uname().nodename
    raise RuntimeError(f"[{owner}] no usable GPU on node {node} (torch {torch.__version__}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}); "
                       f"leave this node out of the job, or set compute.allow_cpu for a run on the CPU")


def _release() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _persistent_message(owner: str) -> str:
    import torch
    free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
    return (f"[{owner}] out of GPU memory at a batch of 1 with {free / 1024 ** 3:.1f} of {total / 1024 ** 3:.1f} GiB free; the model and its states do not fit "
            f"this card, so a job on a card with more memory runs this unit")


def in_halves(run: Callable[[int, int], object], n: int, owner: str) -> List:
    import torch
    out: List = []
    pending = [(0, n)] if n else []
    while pending:
        a, b = pending.pop()
        oom = False
        try:
            out.append(run(a, b))
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            _release()
            if b - a == 1:
                raise GPUTooSmall(_persistent_message(owner))
            mid = (a + b) // 2
            pending.extend([(mid, b), (a, mid)])
    return out


def backward_in_pieces(piece_loss: Callable[[int, int], object], n: int, zero_grad: Callable[[], None], state: Dict, owner: str) -> float:
    import torch
    size = min(n, int(state.get("piece", n)))
    while True:
        oom = False
        try:
            total = 0.0
            for a in range(0, n, size):
                b = min(n, a + size)
                loss = piece_loss(a, b) * ((b - a) / n)
                loss.backward()
                total += float(loss.detach())
            return total
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            zero_grad()
            _release()
            if size == 1:
                raise GPUTooSmall(_persistent_message(owner))
            size = max(1, size // 2)
            state["piece"] = size
