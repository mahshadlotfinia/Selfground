"""
Inference/hub_utils.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import gc
import os
import shutil
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Set

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")


WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack", ".h5")
DEFAULT_HUB_TIMEOUT_S = 30.0
_HUB_STATE = {"timeout_s": None, "ipv4": False}


def prepare_hub(timeout_s: Optional[float] = None) -> None:
    import socket
    import httpx
    import huggingface_hub
    from huggingface_hub.utils import _http
    from huggingface_hub import constants
    seconds = float(timeout_s) if timeout_s is not None else (_HUB_STATE["timeout_s"] or DEFAULT_HUB_TIMEOUT_S)
    if seconds != _HUB_STATE["timeout_s"]:
        def client() -> httpx.Client:
            c = _http.default_client_factory()
            c.timeout = httpx.Timeout(seconds)
            return c
        huggingface_hub.set_client_factory(client)
        _HUB_STATE["timeout_s"] = seconds
    constants.HF_HUB_DOWNLOAD_TIMEOUT = max(int(constants.HF_HUB_DOWNLOAD_TIMEOUT), int(seconds))
    constants.HF_HUB_ETAG_TIMEOUT = max(int(constants.HF_HUB_ETAG_TIMEOUT), int(seconds))
    if not _HUB_STATE["ipv4"] and os.environ.get("SELFGROUND_ALLOW_IPV6", "") != "1":
        resolve = socket.getaddrinfo

        def ipv4_only(host, port, family=0, *args, **kwargs):
            return resolve(host, port, socket.AF_INET, *args, **kwargs)
        socket.getaddrinfo = ipv4_only
        _HUB_STATE["ipv4"] = True


def hub_timeout() -> float:
    prepare_hub()
    return float(_HUB_STATE["timeout_s"])


@contextmanager
def _offline_cache():
    from huggingface_hub import constants
    old_env, old_flag = os.environ.get("HF_HUB_OFFLINE"), constants.HF_HUB_OFFLINE
    os.environ["HF_HUB_OFFLINE"], constants.HF_HUB_OFFLINE = "1", True
    try:
        yield
    finally:
        constants.HF_HUB_OFFLINE = old_flag
        if old_env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = old_env


def _bounded_cache(load, seconds):
    if threading.current_thread() is not threading.main_thread():
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(load)
        try:
            return future.result(timeout=seconds)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    previous = signal.getsignal(signal.SIGALRM)

    def expired(signum, frame):
        raise TimeoutError(f"model cache loading exceeded {seconds:g} seconds")
    signal.signal(signal.SIGALRM, expired)
    timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return load()
    finally:
        signal.setitimer(signal.ITIMER_REAL, *timer)
        signal.signal(signal.SIGALRM, previous)


def hub_load(load: Callable[[bool], object], cache_timeout_s: float = 90.0):
    try:
        with _offline_cache():
            return _bounded_cache(lambda: load(True), cache_timeout_s)
    except TimeoutError:
        raise
    except Exception:
        pass
    if os.environ.get("SELFGROUND_FETCH", "").lower() == "off":
        from Inference.resume_utils import MissingInput
        raise MissingInput("the files are absent from the local hub cache and SELFGROUND_FETCH=off")
    prepare_hub()
    return load(False)


def gated_refusal(exc: Optional[BaseException]) -> bool:
    from huggingface_hub.errors import GatedRepoError
    while exc is not None:
        if isinstance(exc, GatedRepoError) or any(code in str(exc) for code in ("401 Client Error", "403 Client Error")):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


_ST_DTYPES = ("BF16", "F16", "F32", "F64", "I64", "I32", "I16", "I8", "U8", "BOOL", "F8_E4M3", "F8_E5M2")
_RANGE_GAP, _RANGE_PIECE = 16 * 1024 ** 2, 64 * 1024 ** 2


def _torch_dtype(name: str):
    import torch
    table = dict(zip(_ST_DTYPES, (torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.int64, torch.int32, torch.int16, torch.int8,
                                  torch.uint8, torch.bool, torch.float8_e4m3fn, torch.float8_e5m2)))
    if name not in table:
        raise ValueError(f"the safetensors dtype {name} is not handled")
    return table[name]


def _fetch(fs, path: str, a: int, b: int, attempts: int) -> bytes:
    import time
    for attempt in range(attempts - 1):
        try:
            return fs.cat_file(path, start=a, end=b)
        except (OSError, ConnectionError, TimeoutError):
            time.sleep(2 ** attempt)
    return fs.cat_file(path, start=a, end=b)


def _read_range(fs, path: str, start: int, end: int, attempts: int = 5) -> bytes:
    out = bytearray()
    for a in range(start, end, _RANGE_PIECE):
        b = min(end, a + _RANGE_PIECE)
        piece = _fetch(fs, path, a, b, attempts)
        if len(piece) != b - a:
            raise OSError(f"{path}: asked for {b - a} bytes at {a}, got {len(piece)}")
        out += piece
    return bytes(out)


def _remote_tensors(repo: str, revision: str, filename: str, keep: Callable[[str], bool], token: Optional[str]) -> Dict:
    import json
    import struct
    import torch
    from huggingface_hub import HfFileSystem
    prepare_hub()
    fs = HfFileSystem(token=token)
    path = f"{repo}@{revision}/{filename}"
    size = struct.unpack("<Q", _read_range(fs, path, 0, 8))[0]
    header = json.loads(_read_range(fs, path, 8, 8 + size))
    base = 8 + size
    wanted = sorted(((k, v) for k, v in header.items() if k != "__metadata__" and keep(k)), key=lambda kv: kv[1]["data_offsets"][0])
    groups: List[list] = []
    for key, meta in wanted:
        a, b = meta["data_offsets"]
        if groups and a - groups[-1][1] <= _RANGE_GAP:
            groups[-1][1] = max(groups[-1][1], b)
            groups[-1][2].append((key, meta))
        else:
            groups.append([a, b, [(key, meta)]])
    out = {}
    for a, b, members in groups:
        blob = _read_range(fs, path, base + a, base + b)
        for key, meta in members:
            s, e = meta["data_offsets"]
            dtype = _torch_dtype(meta["dtype"])
            out[key] = torch.frombuffer(bytearray(blob[s - a:e - a]), dtype=dtype).reshape(meta["shape"]) if e > s else torch.empty(meta["shape"], dtype=dtype)
    return out


def file_tensors(repo: str, revision: str, filename: str, keep: Callable[[str], bool], token: Optional[str], cache_dir: str) -> Dict:
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    try:
        path = hf_hub_download(repo, filename, revision=revision, token=token, local_files_only=True)
    except Exception:
        path = None
    cached = os.path.join(cache_dir, repo.replace("/", "--"), revision, filename)
    stamp = {"repo": repo, "revision": revision, "file": filename}
    if path is None and os.path.exists(cached):
        with safe_open(cached, framework="pt", device="cpu") as f:
            if f.metadata() == stamp:
                path = cached
    if path is not None:
        with safe_open(path, framework="pt", device="cpu") as f:
            return {k: f.get_tensor(k) for k in f.keys() if keep(k)}
    if os.environ.get("SELFGROUND_FETCH", "").lower() == "off":
        from Inference.resume_utils import MissingInput
        raise MissingInput(f"{repo}/{filename} is absent from the local caches and SELFGROUND_FETCH=off")
    tensors = _remote_tensors(repo, revision, filename, keep, token)
    os.makedirs(os.path.dirname(cached), exist_ok=True)
    tmp = f"{cached}.{os.getpid()}.tmp"
    save_file({k: v.contiguous() for k, v in tensors.items()}, tmp, metadata=stamp)
    os.replace(tmp, cached)
    return tensors


def purge_tensor_cache(repo: str, cache_dir: str, enabled: bool) -> None:
    folder = os.path.join(cache_dir, repo.replace("/", "--"))
    if enabled and os.path.isdir(folder):
        shutil.rmtree(folder, ignore_errors=True)


def hub_folder(repo: str) -> str:
    from huggingface_hub import constants
    try:
        from huggingface_hub import repo_folder_name
        name = repo_folder_name(repo_id=repo, repo_type="model")
    except ImportError:
        name = "models--" + repo.replace("/", "--")
    return os.path.join(constants.HF_HUB_CACHE, name)


def cached_weights(repo: str) -> Optional[Set[str]]:
    folder = hub_folder(repo)
    if not os.path.isdir(folder):
        return None
    return {os.path.relpath(os.path.join(r, f), folder) for r, _, fs in os.walk(os.path.join(folder, "snapshots")) for f in fs if f.endswith(WEIGHT_SUFFIXES)}


def purge_downloaded(repo: str, before: Optional[Set[str]], enabled: bool) -> None:
    if not enabled:
        return
    folder = hub_folder(repo)
    if not os.path.isdir(folder):
        return
    new = sorted((cached_weights(repo) or set()) - (before or set()))
    if before is not None and not new:
        return
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    try:
        if before is None:
            shutil.rmtree(folder)
        else:
            for rel in new:
                link = os.path.join(folder, rel)
                blob = os.path.realpath(link)
                os.remove(link)
                if blob != os.path.abspath(link) and os.path.exists(blob):
                    os.remove(blob)
    except OSError:
        pass
