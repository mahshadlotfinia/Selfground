"""
Inference/resume_utils.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import functools
import hashlib
import json
import os
import shutil
import socket
import subprocess
import time
import uuid
import zipfile
from contextlib import contextmanager, nullcontext
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


class MissingInput(Exception):
    pass


class ClaimedElsewhere(MissingInput):
    pass


class IncompatibleArtifact(Exception):
    pass


class GateFailure(Exception):
    pass


_PASSING: List[bool] = []


def passing() -> bool:
    return bool(_PASSING)


def _safe(s) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s))


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def ensure_parent(path: str) -> str:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    return parent


def _atomic_write(path: str, write: Callable[[str], None], suffix: str = "") -> None:
    for paths in _WRITE_RECORDERS:
        paths.append(path)
    ensure_parent(path)
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp{suffix}"
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _fsync_file(path: str) -> None:
    with open(path, "rb+") as f:
        f.flush()
        os.fsync(f.fileno())


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json_atomic(path: str, obj) -> None:
    def _write(tmp):
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2, default=_json_default, ensure_ascii=True)
            f.flush()
            os.fsync(f.fileno())
    _atomic_write(path, _write)


def write_csv_atomic(df: pd.DataFrame, path: str, index: bool = False) -> None:
    def _write(tmp):
        df.to_csv(tmp, index=index)
        _fsync_file(tmp)
    _atomic_write(path, _write)


def write_npz_atomic(path: str, compressed: bool = False, **arrays) -> None:
    save = np.savez_compressed if compressed else np.savez
    _atomic_write(path, lambda tmp: save(tmp, **arrays), suffix=".npz")


def write_jsonl_atomic(path: str, records: List[Dict]) -> None:
    def _write(tmp):
        with open(tmp, "w", encoding="ascii") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=True, default=_json_default) + "\n")
            f.flush()
            os.fsync(f.fileno())
    _atomic_write(path, _write)


def digest_file(path: str) -> Optional[str]:
    try:
        h = hashlib.blake2b(digest_size=16)
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def params_path(artifact_path: str) -> str:
    return artifact_path + ".params.json"


def write_build_params(artifact_path: str, params: Dict) -> None:
    write_json_atomic(params_path(artifact_path), params)


def read_build_params(artifact_path: str) -> Optional[Dict]:
    p = params_path(artifact_path)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            stored = json.load(f)
        return stored if isinstance(stored, dict) else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _comparable(value):
    if isinstance(value, dict):
        return {k: _comparable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_comparable(v) for v in value]
    return None if isinstance(value, float) and value != value else value


def _moved_keys(stored: Dict, expected: Dict, prefix: str = "") -> List:
    moved = []
    for k, want in expected.items():
        if k not in stored:
            continue
        was = stored[k]
        name = f"{prefix}{k}"
        if isinstance(was, dict) and isinstance(want, dict):
            moved.extend(_moved_keys(was, want, prefix=f"{name}."))
        elif was != want:
            moved.append((name, was, want))
    return moved


def check_build_params(artifact_path: str, expected: Dict, owner: str, raise_on_mismatch: bool = False) -> bool:
    stored = read_build_params(artifact_path)
    if stored is None:
        return True
    moved = _moved_keys(_comparable(stored), _comparable(json.loads(json.dumps(expected, default=_json_default))))
    if not moved:
        return True
    lines = "\n  ".join(f"{k}: {was!r} -> {now!r}" for k, was, now in moved)
    msg = f"[{owner}] REBUILD: {os.path.basename(artifact_path)} was built under different parameters.\n  {lines}"
    if raise_on_mismatch:
        raise IncompatibleArtifact(msg)
    return False


_JSONL_WARNED = set()


def read_jsonl(path: str, owner: str = "resume_utils") -> List[Dict]:
    rows: List[Dict] = []
    if not os.path.exists(path):
        return rows
    bad = 0
    with open(path, "rb") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                bad += 1
    if bad and path not in _JSONL_WARNED:
        _JSONL_WARNED.add(path)
    return rows


def unit_cache_path(partial_dir: str, group: str, unit: str) -> str:
    return os.path.join(partial_dir, f"{_safe(group)}__{_safe(unit)}.jsonl")


_UNIT_VALIDATION: Dict = {}


def unit_done(partial_dir: str, group: str, unit: str, require_rows: bool = False) -> bool:
    path = unit_cache_path(partial_dir, group, unit)
    try:
        st = os.stat(path)
    except OSError:
        return False
    signature = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
    cached = _UNIT_VALIDATION.get(path)
    if cached is None or cached[0] != signature:
        count = 0
        try:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        if not isinstance(json.loads(line), dict):
                            return False
                        count += 1
        except (OSError, ValueError, UnicodeError):
            return False
        _UNIT_VALIDATION[path] = (signature, count)
    else:
        count = cached[1]
    return not require_rows or count > 0


def write_unit_rows(partial_dir: str, group: str, unit: str, rows: List[Dict]) -> None:
    ensure_dir(partial_dir)

    def _write(tmp):
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=True, default=_json_default) + "\n")
            f.flush()
            os.fsync(f.fileno())
    _atomic_write(unit_cache_path(partial_dir, group, unit), _write)


def load_group_rows(partial_dir: str, group: str, units: Sequence[str]) -> List[Dict]:
    rows: List[Dict] = []
    for unit in units:
        path = unit_cache_path(partial_dir, group, unit)
        if os.path.exists(path):
            rows.extend(read_jsonl(path))
    return rows


def clear_partial_dir(partial_dir: str) -> None:
    if not os.path.isdir(partial_dir):
        return
    for name in os.listdir(partial_dir):
        if name.startswith("claim__"):
            continue
        path = os.path.join(partial_dir, name)
        try:
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
        except OSError:
            pass


def run_units_resumable(partial_dir: str, group: str, units: Sequence[str], compute_unit: Callable[[str], List[Dict]],
                        progress_desc: Optional[str] = None, require_rows: bool = False, use_claims: bool = False,
                        status_file: Optional[str] = None, build_params: Optional[Dict] = None,
                        stale_after_s: Optional[float] = None, wait: bool = True) -> pd.DataFrame:
    stale = _CLAIM_STALE_AFTER_S if stale_after_s is None else float(stale_after_s)
    ensure_dir(partial_dir)
    if build_params is not None:
        stamp = os.path.join(partial_dir, f"{_safe(group)}__build_params.json")
        if not check_build_params(stamp, build_params, owner=group):
            if use_claims and not claim_unit(partial_dir, f"{group}__reset", stale):
                raise MissingInput(f"[{group}] another job is clearing partials built under other parameters.")
            try:
                if not check_build_params(stamp, build_params, owner=group):
                    clear_partial_dir(partial_dir)
                    ensure_dir(partial_dir)
            finally:
                if use_claims:
                    release_claim(partial_dir, f"{group}__reset")
        write_build_params(stamp, build_params)
    pending = [u for u in units if not unit_done(partial_dir, group, u, require_rows)]
    n_skipped = 0
    mine = set()

    def _compute(unit):
        nonlocal n_skipped
        tag = f"{group}__{unit}"
        try:
            try:
                with claim_beat(partial_dir, tag) if use_claims else nullcontext():
                    rows = compute_unit(unit)
            except MissingInput:
                n_skipped += 1
                mine.add(unit)
                return
            write_unit_rows(partial_dir, group, unit, rows)
            mine.add(unit)
        finally:
            if use_claims:
                release_claim(partial_dir, tag)
        if status_file:
            append_status(status_file, f"{group}: {unit} wrote {len(rows)} row(s)")

    def _run(candidates, desc):
        from tqdm import tqdm
        for unit in tqdm(candidates, desc=desc, unit="unit"):
            if unit_done(partial_dir, group, unit, require_rows):
                continue
            if use_claims and not claim_unit(partial_dir, f"{group}__{unit}", stale):
                continue
            if use_claims and unit_done(partial_dir, group, unit, require_rows):
                release_claim(partial_dir, f"{group}__{unit}")
                continue
            _compute(unit)

    _run(pending, progress_desc or f"[{group}]")
    if use_claims and (not wait or passing()):
        held = [u for u in units if u not in mine and not unit_done(partial_dir, group, u, require_rows)]
        if held:
            raise ClaimedElsewhere(f"[{group}] {len(held)} of {len(units)} unit(s) are with another job (first: {held[0]})")
    if use_claims:
        for unit in [u for u in units if u not in mine and not unit_done(partial_dir, group, u, require_rows)]:
            if claim_or_wait(partial_dir, f"{group}__{unit}", lambda unit=unit: unit_done(partial_dir, group, unit, require_rows)):
                _compute(unit)
    elsewhere = [u for u in units if u not in mine and not unit_done(partial_dir, group, u, require_rows)]
    if elsewhere:
        raise MissingInput(f"[{group}] {len(elsewhere)} of {len(units)} unit(s) are unfinished (first: {elsewhere[0]}).")
    frames = [pd.DataFrame(read_jsonl(unit_cache_path(partial_dir, group, unit))) for unit in units]
    frames = [frame for frame in frames if len(frame)]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.attrs["n_skipped"] = n_skipped
    out.attrs["n_units"] = len(units)
    return out


def append_status(status_file: str, message: str) -> None:
    ensure_parent(status_file)
    with open(status_file, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}\n")
        f.flush()
        os.fsync(f.fileno())


def status_path(cfg: Dict, stage: str) -> str:
    return os.path.join(cfg["outputs"]["status_dir"], f"{stage}_status.txt")


_CLAIM_STALE_AFTER_S = 21600.0
_TAKEOVER_LOCK_S = 600.0
_LIVE_CLAIMS: set = set()
_CLAIM_TOKENS: Dict[str, str] = {}


def _claim_path(claims_dir: str, tag: str) -> str:
    return os.path.join(claims_dir, f"claim__{_safe(tag)}.json")


def _slurm_job_state(job_id: str) -> str:
    if not job_id:
        return "unknown"
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(job_id)], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if out.returncode != 0:
        return "gone" if "invalid job id" in (out.stderr or "").lower() else "unknown"
    return "gone" if out.stdout.strip() == "" else "alive"


def _owner_state(claim: Dict) -> str:
    state = _slurm_job_state(str(claim.get("slurm_job_id", "")))
    if state != "unknown" or claim.get("host") != socket.gethostname():
        return state
    try:
        pid = int(claim.get("pid", 0))
    except (TypeError, ValueError):
        return "unknown"
    if pid <= 0:
        return "unknown"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "gone"
    except OSError:
        return "unknown"
    return "alive"


def _read_claim(path: str) -> Dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _remove_own_claim(path: str) -> None:
    token = _CLAIM_TOKENS.pop(path, None)
    _LIVE_CLAIMS.discard(path)
    if not os.path.exists(path):
        return
    if token is not None and _read_claim(path).get("token") not in (None, token):
        return
    try:
        os.remove(path)
    except OSError:
        pass


_LINK_WARNED = False


def _create_claim(path: str, token: str) -> bool:
    global _LINK_WARNED
    tmp = f"{path}.{token}.tmp"
    with open(tmp, "w") as f:
        json.dump({"host": socket.gethostname(), "pid": os.getpid(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
                   "claimed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "token": token}, f, ensure_ascii=True)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    except OSError:
        if not _LINK_WARNED:
            _LINK_WARNED = True
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f, open(tmp) as src:
            f.write(src.read())
        return True
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _take_over(path: str, expired: Dict, token: str) -> bool:
    lock = f"{path}.takeover"
    if not _create_claim(lock, token):
        try:
            if time.time() - os.path.getmtime(lock) > _TAKEOVER_LOCK_S:
                os.remove(lock)
        except OSError:
            pass
        return False
    try:
        if _read_claim(path) != expired:
            return False
        try:
            os.remove(path)
        except OSError:
            return False
        return _create_claim(path, token)
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass


def claim_unit(claims_dir: str, tag: str, stale_after_s: float = _CLAIM_STALE_AFTER_S) -> bool:
    ensure_dir(claims_dir)
    path = _claim_path(claims_dir, tag)
    token = uuid.uuid4().hex
    if not _create_claim(path, token):
        claim = _read_claim(path)
        try:
            age = time.time() - os.path.getmtime(path)
        except OSError:
            return False
        owner = _owner_state(claim)
        if owner == "alive" or (owner == "unknown" and age < stale_after_s):
            return False
        if not claim or not _take_over(path, claim, token):
            return False
    _LIVE_CLAIMS.add(path)
    _CLAIM_TOKENS[path] = token
    return True


def claim_or_wait(claims_dir: str, tag: str, is_done: Callable[[], bool], stale_after_s: float = 1800.0,
                  poll_s: float = 10.0) -> bool:
    last_note, pause = 0.0, 1.0
    while True:
        if is_done():
            return False
        if claim_unit(claims_dir, tag, stale_after_s):
            if is_done():
                release_claim(claims_dir, tag)
                return False
            return True
        if time.time() - last_note > 60.0:
            last_note = time.time()
        time.sleep(pause)
        pause = min(2.0 * pause, poll_s)


@contextmanager
def claim_beat(claims_dir: str, tag: str, every_s: float = 60.0):
    import threading
    path = _claim_path(claims_dir, tag)
    stop = threading.Event()

    def beat():
        while not stop.wait(every_s):
            token = _CLAIM_TOKENS.get(path)
            if token is not None and _read_claim(path).get("token") == token:
                try:
                    os.utime(path, None)
                except OSError:
                    pass
    thread = threading.Thread(target=beat, name=f"claim beat {tag}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def release_claim(claims_dir: str, tag: str) -> None:
    _remove_own_claim(_claim_path(claims_dir, tag))


_ARCHIVE_VALIDATION: Dict = {}


def archive_valid(path: str) -> bool:
    try:
        st = os.stat(path)
        signature = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
        if _ARCHIVE_VALIDATION.get(path) == signature:
            return True
        with zipfile.ZipFile(path) as archive:
            if not archive.namelist() or archive.testzip() is not None:
                return False
        _ARCHIVE_VALIDATION[path] = signature
        return True
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def run_build_unit(cfg: Dict, tag: str, artifact: str, params: Dict, is_valid: Callable[[], bool], build: Callable[[], None],
                   wait: bool = True) -> bool:
    claims = cfg["outputs"]["claims_dir"]

    def done():
        return (os.path.exists(artifact) and read_build_params(artifact) is not None and check_build_params(artifact, params, owner=tag)
                and (not artifact.endswith(".npz") or archive_valid(artifact)) and is_valid())
    if wait:
        owned = claim_or_wait(claims, tag, done)
    elif done():
        owned = False
    elif not claim_unit(claims, tag):
        raise ClaimedElsewhere(f"{tag} is with another job")
    elif done():
        release_claim(claims, tag)
        owned = False
    else:
        owned = True
    if not owned:
        return False
    try:
        with claim_beat(claims, tag):
            build()
            if not is_valid() or (artifact.endswith(".npz") and not archive_valid(artifact)):
                raise ValueError(f"[{tag}] the completed build failed its artifact validation: {artifact}")
        write_build_params(artifact, params)
    finally:
        release_claim(claims, tag)
    return True


def run_build_units(attempts: List[Tuple[str, Callable[[bool], object]]], desc: str) -> None:
    from tqdm import tqdm
    held = []
    for tag, attempt in tqdm(attempts, desc=desc, unit="unit"):
        try:
            attempt(False)
        except ClaimedElsewhere:
            held.append((tag, attempt))
    if held and passing():
        raise ClaimedElsewhere(f"{len(held)} of {len(attempts)} unit(s) of {desc} are with other jobs (first: {held[0][0]})")
    for tag, attempt in held:
        attempt(True)


_WRITE_RECORDERS: List[List[str]] = []


@contextmanager
def recording_writes():
    paths: List[str] = []
    _WRITE_RECORDERS.append(paths)
    try:
        yield paths
    finally:
        _WRITE_RECORDERS.remove(paths)


def write_csv_if_changed(df: pd.DataFrame, path: str) -> bool:
    for paths in _WRITE_RECORDERS:
        paths.append(path)
    ensure_parent(path)
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        df.to_csv(tmp, index=False)
        same = os.path.exists(path) and os.path.getsize(path) == os.path.getsize(tmp)
        if same:
            with open(path, "rb") as old, open(tmp, "rb") as new:
                for block in iter(lambda: new.read(1 << 20), b""):
                    if old.read(len(block)) != block:
                        same = False
                        break
        if same:
            return False
        _fsync_file(tmp)
        os.replace(tmp, path)
        return True
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


PROJECT = "Selfground"
CODE_DIRS = ("analysis", "config", "data_loader", "features", "heads", "inference", "Inference", "models", "training")


def _code_digest() -> str:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.blake2b(digest_size=16)
    for d in CODE_DIRS:
        for root, dirs, files in os.walk(os.path.join(repo, d)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for f in sorted(files):
                if f.endswith(".py"):
                    with open(os.path.join(root, f), "rb") as fh:
                        h.update(os.path.relpath(os.path.join(root, f), repo).encode("utf-8") + b"\0" + fh.read())
    return h.hexdigest()


def _fingerprints(files: List[str]) -> Dict:
    out = {}
    for f in files:
        try:
            st = os.stat(f)
            out[f] = [int(st.st_size), int(st.st_mtime_ns)]
        except OSError:
            out[f] = None
    return out


def _line_stamp(cfg: Dict, version: int, files: List[str]) -> Dict:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return {"version": int(version), "code": _code_digest(), "config": hashlib.blake2b(blob, digest_size=16).hexdigest(), "files": _fingerprints(files)}


def single_shot_line(tag: str, inputs: Callable[[Dict], List[str]], version: int = 1, skip: bool = True) -> Callable:
    def wrap(fn):
        @functools.wraps(fn)
        def line(cfg_path: str, *args, **kwargs):
            from config.serde import read_config
            cfg = read_config(cfg_path)[PROJECT]
            claims, record = cfg["outputs"]["claims_dir"], os.path.join(cfg["outputs"]["status_dir"], tag)

            def current():
                if not skip or not os.path.exists(params_path(record)):
                    return False
                old = read_build_params(record)
                if not isinstance(old, dict):
                    return False
                outputs = old.pop("outputs", None)
                return outputs is not None and outputs == _fingerprints(list(outputs)) and old == _line_stamp(cfg, version, inputs(cfg))
            if passing():
                if current():
                    return None
                if not claim_unit(claims, tag):
                    raise ClaimedElsewhere(f"{tag} is with another job")
                if current():
                    release_claim(claims, tag)
                    return None
            elif not claim_or_wait(claims, tag, current):
                return None
            try:
                stamp = _line_stamp(cfg, version, inputs(cfg))
                with recording_writes() as written, claim_beat(claims, tag):
                    result = fn(cfg_path, *args, **kwargs)
                stamp["outputs"] = _fingerprints(sorted(set(written)))
                write_build_params(record, stamp)
                return result
            finally:
                release_claim(claims, tag)
        return line
    return wrap
