"""
data_loader/downloads.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import uuid
import zipfile
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data_loader.build_utils import cap_keys, capped_count, draw_capped
from Inference.resume_utils import (MissingInput, append_status, digest_file, load_group_rows, read_build_params, run_build_unit, run_build_units,
                                    run_units_resumable, status_path, write_csv_atomic, write_json_atomic, write_npz_atomic)


PROJECT = "Selfground"
VERSION = 2
LNDB_VERSION = 3
NEW_EXTERNALS_VERSION = 2
NAMES = ("bus_uclm", "busi_whu", "isic2020", "lndb")
INDEX_COLUMNS = ["id", "source", "image", "source_width", "source_height", "n_mask_files", "mask", "mask_resized"]
LNDB_COLUMNS = ["id", "source", "file", "kind", "split", "n_slices", "foreign_slices", "n_readers", "anatomy_mask", "nodule_mask", "reader_masks", "n_nodules",
                "n_marked_3mm", "nodules"]
RAR_SIGNATURE = b"Rar!\x1a\x07"
SPHERE_3MM = 4.0 / 3.0 * np.pi * 1.5 ** 3


def _bsdtar() -> str:
    path = shutil.which("bsdtar")
    if path is None:
        raise RuntimeError("the preprocessing reads RAR archives through bsdtar (libarchive), and bsdtar is not on PATH")
    return path


class RawSource:

    def __init__(self, path: str):
        outer, _, member = path.partition("!")
        if not os.path.exists(outer):
            raise MissingInput(f"the download {outer} is not on disk")
        self.path = path
        self._zip, self._tar, self._members = None, None, None
        if member:
            with zipfile.ZipFile(outer) as z:
                if member not in z.namelist():
                    raise ValueError(f"{outer} has no member {member}")
                self._zip = zipfile.ZipFile(io.BytesIO(z.read(member)))
            self.kind = "zip"
        elif os.path.isdir(outer):
            self.kind = "dir"
        elif zipfile.is_zipfile(outer):
            self.kind = "zip"
        else:
            with open(outer, "rb") as fh:
                head = fh.read(len(RAR_SIGNATURE))
            self.kind = "rar" if head == RAR_SIGNATURE else "tar" if tarfile.is_tarfile(outer) else None
        if self.kind is None:
            raise ValueError(f"{outer} is neither a directory, a zip, a RAR archive, nor a tar")

    def names(self) -> List[str]:
        if self._members is None:
            if self.kind == "dir":
                out = []
                for root, dirs, files in os.walk(self.path):
                    dirs.sort()
                    out += [os.path.relpath(os.path.join(root, f), self.path) for f in sorted(files)]
                self._members = {n: n for n in out}
            elif self.kind == "zip":
                self._zip = self._zip or zipfile.ZipFile(self.path)
                self._members = {i.filename: i for i in self._zip.infolist() if not i.is_dir()}
            elif self.kind == "rar":
                listing = subprocess.run([_bsdtar(), "-tvf", self.path], capture_output=True, text=True, check=True).stdout
                fields = [line.split(None, 8) for line in listing.splitlines()]
                self._members = {f[8]: int(f[4]) for f in fields if len(f) == 9 and not f[0].startswith("d")}
            else:
                self._tar = tarfile.open(self.path)
                self._members = {m.name: m for m in self._tar.getmembers() if m.isfile()}
        return sorted(self._members)

    def _rar_member(self, name: str, out) -> subprocess.CompletedProcess:
        if re.search(r"[*?\[\\]", name):
            raise ValueError(f"{self.path}: the member name {name!r} contains a pattern character")
        p = subprocess.run([_bsdtar(), "-xOf", self.path, name], stdout=out, stderr=subprocess.PIPE)
        if p.returncode != 0:
            raise ValueError(f"{self.path}: bsdtar could not read {name}: {p.stderr.decode(errors='replace').strip()}")
        return p

    def read(self, name: str) -> bytes:
        self.names()
        if self.kind == "dir":
            with open(os.path.join(self.path, name), "rb") as f:
                return f.read()
        if self.kind == "zip":
            return self._zip.read(self._members[name])
        if self.kind == "rar":
            data = self._rar_member(name, subprocess.PIPE).stdout
            if len(data) != self._members[name]:
                raise ValueError(f"{self.path}: {name} gave {len(data)} bytes, and the listing says {self._members[name]}")
            return data
        return self._tar.extractfile(self._members[name]).read()

    def copy_to(self, name: str, dest: str) -> None:
        self.names()
        if self.kind == "dir":
            shutil.copyfile(os.path.join(self.path, name), dest)
        elif self.kind == "rar":
            with open(dest, "wb") as fh:
                self._rar_member(name, fh)
            if os.path.getsize(dest) != self._members[name]:
                raise ValueError(f"{self.path}: {name} gave {os.path.getsize(dest)} bytes, and the listing says {self._members[name]}")
        else:
            with open(dest, "wb") as fh, (self._zip.open(self._members[name]) if self.kind == "zip" else self._tar.extractfile(self._members[name])) as src:
                shutil.copyfileobj(src, fh)


def _raw_paths(cfg: Dict, d: Dict) -> List[str]:
    return [os.path.join(cfg["downloads"]["dataprep_dir"], p) for p in d["raw"]]


def preprocessed_folder(cfg: Dict, name: str) -> str:
    return os.path.join(cfg["downloads"]["preprocessed_dir"], cfg["downloads"][name]["folder"])


def dataset_dir(full: Dict, name: str) -> str:
    return os.path.join(full["datasets_root"], full[PROJECT]["downloads"][name]["target"])


def new_manifest_csv(cfg: Dict, set_name: str) -> str:
    return os.path.join(cfg["outputs"]["new_externals_dir"], f"manifest_{set_name}.csv")


def _image_from_bytes(data: bytes) -> np.ndarray:
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        arr = np.asarray(im.convert("RGB" if im.mode in ("RGB", "RGBA", "P", "CMYK", "YCbCr") else "L"))
    if arr.ndim == 3 and np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2]):
        arr = arr[..., 0]
    return arr


def _to_square(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    out = np.zeros((side, side) + arr.shape[2:], dtype=arr.dtype)
    out[top:top + h, left:left + w] = arr
    return out


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).resize((int(width), int(height)), Image.Resampling.BOX)) > 0


def prepare_2d(arr: np.ndarray, rule: str, size: int) -> np.ndarray:
    from PIL import Image
    if rule not in ("direct", "pad"):
        raise ValueError(f"unknown 2D rule {rule!r}")
    sq = _to_square(arr) if rule == "pad" else arr
    return np.asarray(Image.fromarray(sq).resize((size, size), Image.Resampling.LANCZOS))


def prepare_mask(mask: np.ndarray, rule: str, size: int) -> np.ndarray:
    m = _to_square(mask.astype(bool)) if rule == "pad" else mask.astype(bool)
    return _resize_mask(m, size, size)


def _stem(name: str) -> str:
    base = os.path.basename(name)
    for ext in (".nii.gz", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".mha", ".dcm"):
        if base.lower().endswith(ext):
            return base[: -len(ext)]
    return os.path.splitext(base)[0]


def _items_images(src: RawSource, d: Dict) -> List[Dict]:
    img = re.compile(d["image_pattern"])
    return [{"id": n, "name": n} for n in src.names() if img.search(n)]


def _process_image(sources: List[RawSource], item: Dict, d: Dict, out: str, scratch: str) -> List[Dict]:
    from data_loader.render import save_png
    src = sources[item["part"]]
    arr = _image_from_bytes(src.read(item["name"]))
    rel = os.path.join(d["images_out"], os.path.dirname(re.sub(d.get("strip_prefix", r"^$"), "", item["name"])), _stem(item["name"]) + ".png")
    save_png(prepare_2d(arr, d["rule"], int(d["size"])), os.path.join(out, rel))
    row = {"id": item["id"], "source": item["name"], "image": rel, "source_width": int(arr.shape[1]), "source_height": int(arr.shape[0]),
           "n_mask_files": 0, "mask": "", "mask_resized": False}
    if d.get("mask_regex"):
        folder = os.path.dirname(item["name"])
        parent = os.path.dirname(folder)
        pattern = re.compile(d["mask_regex"].format(parentp=re.escape(parent + "/") if parent else "", stem=re.escape(_stem(item["name"]))))
        masks = [n for n in src.names() if pattern.search(n)]
        row["n_mask_files"] = len(masks)
        if masks:
            union = np.zeros(arr.shape[:2], dtype=bool)
            for n in masks:
                m = _image_from_bytes(src.read(n))
                m = m > 0 if m.ndim == 2 else (m > 0).any(axis=-1)
                if m.shape != union.shape:
                    m = _resize_mask(m, union.shape[1], union.shape[0])
                    row["mask_resized"] = True
                union |= m
            mrel = os.path.join(d["masks_out"], os.path.relpath(rel, d["images_out"]))
            save_png(prepare_mask(union, d["rule"], int(d["size"])).astype(np.uint8) * 255, os.path.join(out, mrel))
            row["mask"] = mrel
    return [row]


_LNDB: Dict[Tuple[str, ...], Dict] = {}


def _items_lndb(src: RawSource, d: Dict) -> List[Dict]:
    pat = re.compile(d["scan_pattern"])
    return [{"id": pat.search(n).group("scan"), "name": n} for n in src.names() if pat.search(n)]


def _lndb_context(sources: List[RawSource], d: Dict) -> Dict:
    key = tuple(s.path for s in sources)
    if key not in _LNDB:
        mpat = re.compile(d["mask_pattern"])
        masks: Dict[str, List] = {}
        found: Dict[str, List] = {}
        for i, s in enumerate(sources):
            for n in s.names():
                m = mpat.search(n)
                if m:
                    masks.setdefault(m.group("scan"), []).append((int(m.group("reader")), i, n))
                if os.path.basename(n) in d["tables"].values():
                    found.setdefault(os.path.basename(n), []).append((i, n))
        bad = {t: len(found.get(t, [])) for t in d["tables"].values() if len(found.get(t, [])) != 1}
        if bad:
            raise ValueError(f"[preprocess] lndb: each annotation table must be in the download once, and these are not: {bad}")
        tables = {k: pd.read_csv(io.BytesIO(sources[found[t][0][0]].read(found[t][0][1])), low_memory=False) for k, t in d["tables"].items()}
        _LNDB[key] = {"masks": {k: sorted(v) for k, v in masks.items()}, **tables}
    return _LNDB[key]


def _read_metaimage(src: RawSource, name: str, tmp: str):
    import SimpleITK as sitk
    header = src.read(name)
    m = re.search(rb"^ElementDataFile\s*=\s*(\S+)\s*$", header, flags=re.MULTILINE)
    data = m.group(1).decode() if m else ""
    if not data or "/" in data or data == "LIST":
        raise ValueError(f"[preprocess] lndb: {name} does not name one data file beside it")
    with open(os.path.join(tmp, os.path.basename(name)), "wb") as fh:
        fh.write(header)
    folder = os.path.dirname(name)
    src.copy_to(f"{folder}/{data}" if folder else data, os.path.join(tmp, data))
    return sitk.ReadImage(os.path.join(tmp, os.path.basename(name)))


def _same_grid(a, b) -> bool:
    return (a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4) and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-6))


def _lndb_consensus(ctx: Dict, cid: int, outlines: Dict[int, np.ndarray], n_readers: int, voxel_mm3: float, level: float,
                    rel: str) -> Tuple[np.ndarray, List[Dict], int]:
    marks = ctx["nodules"][ctx["nodules"]["LNDbID"] == cid]
    outlined = {(int(m.RadID), int(m.FindingID)): bool(m.Nodule == 1 and not np.isclose(m.Volume, SPHERE_3MM)) for m in marks.itertuples()}
    for (r, f), big in outlined.items():
        if big and not (outlines[r] == f).any():
            raise ValueError(f"[preprocess] lndb: reader {r} of LNDb-{cid:04d} outlined finding {f} at 3 mm or more, and the mask has no voxel of it")
    labels = np.zeros(next(iter(outlines.values())).shape, dtype=np.uint8)
    nodules: List[Dict] = []
    marked = 0
    merged = ctx["merged"][ctx["merged"]["LNDbID"] == cid].sort_values("FindingID", kind="mergesort")
    for g in merged.itertuples():
        pairs = list(zip([int(float(v)) for v in str(g.RadID).split(",")], [int(float(v)) for v in str(g.RadFindingID).split(",")]))
        missing = [p for p in pairs if p not in outlined]
        if missing:
            raise ValueError(f"[preprocess] lndb: finding {g.FindingID} of LNDb-{cid:04d} names the marks {missing}, which trainNodules.csv lacks")
        big = [p for p in pairs if outlined[p]]
        marked += bool(big)
        if 2 * len(big) <= n_readers:
            continue
        votes = sum((outlines[r] == f).astype(np.uint8) for r, f in big)
        labels[votes >= level * len(big)] = len(nodules) + 1
        volumes = [float((outlines[r] == f).sum()) * voxel_mm3 for r, f in big]
        nodules.append({"scan": rel, "nodule": len(nodules) + 1, "finding": int(g.FindingID), "n_readers": len(big), "ct_readers": n_readers,
                        "diameter_eq_mm": float(np.mean([(6.0 * v / np.pi) ** (1.0 / 3.0) for v in volumes]))})
    if len(nodules) > 255:
        raise ValueError(f"[preprocess] lndb: LNDb-{cid:04d} has more than 255 consensus nodules")
    return labels, nodules, marked


def _foreign_slices(v8: np.ndarray, min_corr: float) -> List[int]:
    f = v8[:, ::4, ::4].reshape(v8.shape[0], -1).astype(np.float32)
    f -= f.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(f, axis=1)
    flat = norm < 1e-3
    out = set(np.flatnonzero(flat).tolist())
    for order in (list(range(len(f))), list(range(len(f) - 1, -1, -1))):
        live = [z for z in order if not flat[z]]
        for z, inner in zip(live, live[1:]):
            if float(f[z] @ f[inner]) / max(float(norm[z] * norm[inner]), 1e-6) >= min_corr:
                break
            out.add(z)
    return sorted(out)


def _process_lndb(sources: List[RawSource], item: Dict, d: Dict, out: str, scratch: str) -> List[Dict]:
    import SimpleITK as sitk
    from data_loader.volume_utils import lung_mask, window_to_uint8, write_nifti_like
    ctx = _lndb_context(sources, d)
    scan = item["id"]
    cid = int(scan.split("-")[1])
    rel = os.path.join(d["volumes_out"], f"{scan}.nii.gz")
    lrel = os.path.join(d["masks_out"], f"{scan}.nii.gz")
    cts = ctx["cts"]
    os.makedirs(scratch, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        img = _read_metaimage(sources[item["part"]], item["name"], tmp)
        if sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(img.GetDirection()) != "LPS":
            raise ValueError(f"[preprocess] lndb: {scan} is not stored in the LPS orientation")
        hu = sitk.GetArrayFromImage(img)
        v8 = window_to_uint8(hu, float(d["window_center"]), float(d["window_width"]))
        foreign = _foreign_slices(v8, float(d["foreign_min_corr"]))
        write_nifti_like(v8, img, os.path.join(out, rel))
        lungs = lung_mask(hu)
        lungs[foreign] = False
        write_nifti_like(lungs.astype(np.uint8), img, os.path.join(out, lrel))
        row = {"id": scan, "source": f"{os.path.basename(sources[item['part']].path)}!{item['name']}", "file": rel, "kind": "volume", "n_slices": int(hu.shape[0]),
               "foreign_slices": ";".join(str(z) for z in foreign), "anatomy_mask": lrel}
        del hu, v8, lungs
        if cid not in set(cts["LNDbID"].astype(int)):
            return [dict(row, split="test", n_readers="", nodule_mask="", reader_masks="", n_nodules="", n_marked_3mm="", nodules="")]
        n_readers = int(cts.loc[cts["LNDbID"].astype(int) == cid, "RadN"].iloc[0])
        readers = ctx["masks"].get(scan, [])
        if [r for r, _, _ in readers] != list(range(1, n_readers + 1)):
            raise ValueError(f"[preprocess] lndb: {scan} has {n_readers} reader(s) in the CT table and masks of the readers {[r for r, _, _ in readers]}")
        outlines: Dict[int, np.ndarray] = {}
        rels = []
        for r, i, name in readers:
            m = _read_metaimage(sources[i], name, tmp)
            if not _same_grid(m, img):
                raise ValueError(f"[preprocess] lndb: {name} is not on the grid of its CT")
            outlines[r] = sitk.GetArrayFromImage(m).astype(np.uint8)
            if outlines[r][foreign].any():
                raise ValueError(f"[preprocess] lndb: reader {r} of {scan} marked a finding on a slice outside the axial series {foreign}")
            rels.append(os.path.join(d["readers_out"], f"{scan}_rad{r}.nii.gz"))
            write_nifti_like(outlines[r], img, os.path.join(out, rels[-1]))
    labels, nodules, marked = _lndb_consensus(ctx, cid, outlines, n_readers, float(np.prod(img.GetSpacing())), float(d["consensus_level"]), rel)
    nrel = os.path.join(d["nodules_out"], f"{scan}.nii.gz")
    write_nifti_like(labels, img, os.path.join(out, nrel))
    return [dict(row, split="train", n_readers=n_readers, nodule_mask=nrel, reader_masks=";".join(rels), n_nodules=len(nodules), n_marked_3mm=marked,
                 nodules=json.dumps(nodules))]


ADAPTERS = {"images": {"items": _items_images, "process": _process_image, "prepare": None, "columns": INDEX_COLUMNS, "files": ("image", "mask")},
            "lndb": {"items": _items_lndb, "process": _process_lndb, "prepare": _lndb_context, "columns": LNDB_COLUMNS,
                     "files": ("file", "anatomy_mask", "nodule_mask", "reader_masks")}}


def _settings(d: Dict) -> Dict:
    return {k: v for k, v in d.items() if k not in ("raw", "expected_gb", "target", "folder", "workers")}


def _item_settings(d: Dict) -> Dict:
    return {k: v for k, v in _settings(d).items() if k != "overlap"}


def _tree_size_gb(path: str) -> float:
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, files in os.walk(path) for f in files) / 1024 ** 3


def _index_files(index: pd.DataFrame, columns) -> List[str]:
    return [p for c in columns for v in index[c].astype(str) for p in v.split(";") if p and p != "nan"]


def _preprocessed_valid(out: str, d: Dict) -> bool:
    adapter = ADAPTERS[d["adapter"]]
    path = os.path.join(out, "preprocess_index.csv")
    if not (os.path.exists(path) and os.path.exists(os.path.join(out, "preprocess_report.json"))):
        return False
    if not all(os.path.exists(os.path.join(out, os.path.basename(k))) for k in d.get("keep_files", []) + d.get("copy_files", [])):
        return False
    if d.get("overlap") and not all(os.path.exists(os.path.join(out, d["overlap"][k])) for k in ("archive_out", "shared_out")):
        return False
    index = pd.read_csv(path, low_memory=False, dtype=str, keep_default_na=False)
    if list(index.columns) != adapter["columns"] or not len(index):
        return False
    return all(os.path.exists(os.path.join(out, p)) for p in _index_files(index, adapter["files"]))


def _summary(index: pd.DataFrame, d: Dict) -> Dict:
    if d["adapter"] == "lndb":
        train = index[index["split"] == "train"]
        n = pd.to_numeric(train["n_nodules"]).astype(int)
        return {"train": int(len(train)), "test": int((index["split"] == "test").sum()), "consensus_nodules": int(n.sum()), "ct_with_nodules": int((n > 0).sum()),
                "ct_without_3mm_marks": int((pd.to_numeric(train["n_marked_3mm"]).astype(int) == 0).sum()),
                "reader_masks": int(train["reader_masks"].astype(str).str.split(";").str.len().sum())}
    return {"masks": int((index["mask"] != "").sum()), "masks_resized": int(index["mask_resized"].astype(bool).sum())}


def _remove_temp_files(out: str) -> int:
    n = 0
    for root, _, files in os.walk(out):
        for f in files:
            if re.search(r"\.[0-9]+\.[0-9a-f]{8}\.tmp(\.|$)", f):
                os.remove(os.path.join(root, f))
                n += 1
    return n


OVERLAP_VERSION = 1
SHARED_COLUMNS = ["image_name", "patient_id", "lesion_id", "match", "isic2019_image", "thumb_corr", "corr"]


def _get_json(url: str, timeout: float, tries: int = 6) -> Dict:
    import time
    import urllib.error
    import urllib.request
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "selfground-preprocessing", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429:
                raise
            if k == tries - 1:
                raise RuntimeError(f"{url} failed {tries} times, last with {e}") from e
            time.sleep(5 * 2 ** k)


def _archive_ids(o: Dict, folder: str) -> pd.DataFrame:
    from tqdm import tqdm
    settings = {"api": o["api"], "collection": int(o["collection"]), "page_size": int(o["page_size"])}
    stamp = os.path.join(folder, "settings.json")
    if os.path.isdir(folder):
        try:
            with open(stamp) as fh:
                same = json.load(fh) == settings
        except (OSError, json.JSONDecodeError):
            same = False
        if not same:
            shutil.rmtree(folder)
    if not os.path.isdir(folder):
        write_json_atomic(stamp, settings)
    pages = []
    while os.path.exists(os.path.join(folder, f"page_{len(pages):05d}.json")):
        with open(os.path.join(folder, f"page_{len(pages):05d}.json")) as fh:
            pages.append(json.load(fh))
    url = pages[-1]["next"] if pages else f"{settings['api']}?collections={settings['collection']}&limit={settings['page_size']}"
    bar = tqdm(total=pages[-1]["count"] if pages else None, initial=sum(len(p["results"]) for p in pages), desc="[preprocess] archive ids", unit="image")
    while url:
        data = _get_json(url, float(o["timeout_s"]))
        results = []
        for r in data["results"]:
            clinical = (r.get("metadata") or {}).get("clinical") or {}
            results.append({"isic_id": r["isic_id"], "lesion_id": clinical.get("lesion_id"), "patient_id": clinical.get("patient_id")})
        count = int(data["count"]) if data.get("count") is not None else pages[0]["count"]
        page = {"url": url, "next": data.get("next"), "count": count, "results": results}
        write_json_atomic(os.path.join(folder, f"page_{len(pages):05d}.json"), page)
        pages.append(page)
        bar.total = page["count"]
        bar.update(len(results))
        url = page["next"]
    bar.close()
    rows = pd.DataFrame([r for p in pages for r in p["results"]], columns=["isic_id", "lesion_id", "patient_id"])
    if len(rows) != pages[-1]["count"] or rows["isic_id"].duplicated().any():
        raise ValueError(f"[preprocess] archive ids: {len(rows)} records ({rows['isic_id'].duplicated().sum()} repeated) for a collection of {pages[-1]['count']}; "
                         f"the collection changed while it was fetched, so delete {folder}")
    return rows.sort_values("isic_id", kind="mergesort").reset_index(drop=True)


def _thumb_job(job: Tuple[str, List[str], List[str], int]) -> str:
    import PIL
    from PIL import Image
    path, ids, paths, size = job
    thumbs = np.empty((len(paths), size * size), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            thumbs[i] = np.asarray(im.convert("L").resize((size, size), Image.Resampling.BOX), dtype=np.uint8).ravel()
    write_npz_atomic(path, ids=np.array(ids), size=np.int64(size), version=np.int64(OVERLAP_VERSION), pillow=np.array(PIL.__version__), thumbs=thumbs)
    return path


def _thumbs(folder: str, side: str, ids: List[str], paths: List[str], size: int, workers: int, shard: int = 2000) -> np.ndarray:
    import PIL
    from tqdm import tqdm
    jobs, files = [], []
    for s in range(0, len(ids), shard):
        path = os.path.join(folder, f"{side}_{s:06d}.npz")
        files.append(path)
        current = False
        if os.path.exists(path):
            with np.load(path) as z:
                current = (int(z["version"]) == OVERLAP_VERSION and int(z["size"]) == size and "pillow" in z.files and str(z["pillow"]) == PIL.__version__
                           and z["ids"].tolist() == ids[s:s + shard])
        if not current:
            jobs.append((path, ids[s:s + shard], paths[s:s + shard], size))
    if jobs:
        os.makedirs(folder, exist_ok=True)
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(max(1, min(workers, len(jobs)))) as pool:
            for _ in tqdm(pool.imap_unordered(_thumb_job, jobs), total=len(jobs), desc=f"[preprocess] thumbnails {side}", unit="shard"):
                pass
    out = []
    for path in files:
        with np.load(path) as z:
            out.append(z["thumbs"])
    return np.concatenate(out) if out else np.zeros((0, size * size), np.uint8)


def _unit_rows(t: np.ndarray) -> np.ndarray:
    x = t.astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norm > 0, norm, 1.0)


def _dihedral(t: np.ndarray, size: int, k: int) -> np.ndarray:
    im = np.rot90(t.reshape(len(t), size, size), k % 4, axes=(1, 2))
    return np.ascontiguousarray(im[:, :, ::-1] if k >= 4 else im).reshape(len(t), size * size)


def _thumb_pairs(a: np.ndarray, b: np.ndarray, size: int, min_corr: float, chunk: int = 2048) -> List[Tuple[int, int, int, float]]:
    from tqdm import tqdm
    bu = _unit_rows(b).T.copy()
    pairs = []
    for s in tqdm(range(0, len(a), chunk), desc="[preprocess] thumbnail pairs", unit="chunk"):
        best, arg = None, None
        for k in range(8):
            c = _unit_rows(_dihedral(a[s:s + chunk], size, k)) @ bu
            if best is None:
                best, arg = c, np.zeros(c.shape, dtype=np.int8)
            else:
                better = c > best
                best[better], arg[better] = c[better], k
        i, j = np.nonzero(best >= min_corr)
        pairs += [(s + int(x), int(y), int(arg[x, y]), float(best[x, y])) for x, y in zip(i, j)]
    return pairs


def _gray(path: str, size: int) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((size, size), Image.Resampling.BOX), dtype=np.uint8).reshape(1, size * size)


def _isic_overlap(full: Dict, d: Dict, out: str, stage_dir: str, index: pd.DataFrame) -> Dict:
    from tqdm import tqdm
    cfg = full[PROJECT]
    o = d["overlap"]
    ref = cfg["datasets"]["isic2019"]
    folder = os.path.join(stage_dir, "overlap")
    archive = _archive_ids(o, os.path.join(folder, "archive"))
    gt19 = pd.read_csv(ref["groundtruth_csv"], low_memory=False, usecols=["image"], dtype=str)["image"]
    suffix = ref["downsampled_suffix"]
    ids19 = sorted(gt19.map(lambda x: x[: -len(suffix)] if x.endswith(suffix) else x))
    if ids19 != archive["isic_id"].tolist():
        raise ValueError(f"[preprocess] the archive's collection {o['collection']} has {len(archive)} images and the ISIC 2019 table {len(ids19)}, "
                         f"{len(set(ids19) ^ set(archive['isic_id']))} differing; set downloads.isic2020.overlap.collection to the 2019 training collection")
    write_csv_atomic(archive, os.path.join(out, o["archive_out"]))
    t = _read_table(os.path.join(out, os.path.basename(d["table"])), d)
    c = d["columns"]
    _columns(t, c, "isic2020")
    t = t.assign(_stem=t[c["image"]].map(lambda x: _stem(str(x)))).sort_values("_stem", kind="mergesort").reset_index(drop=True)
    images20 = dict(zip(index["image"].map(_stem), index["image"]))
    if set(t["_stem"]) != set(images20):
        raise ValueError(f"[preprocess] isic2020: the table and the images differ in {len(set(t['_stem']) ^ set(images20))} names")
    shared = []

    def add(rows: pd.DataFrame, match: str, others: List[str], thumb_corr=None, corr=None) -> None:
        for k, (_, r) in enumerate(rows.iterrows()):
            shared.append({"image_name": r["_stem"], "patient_id": r[c["patient"]], "lesion_id": r[c["lesion"]], "match": match, "isic2019_image": others[k],
                           "thumb_corr": None if thumb_corr is None else thumb_corr[k], "corr": None if corr is None else corr[k]})

    for kind in ("lesion", "patient"):
        known = archive.dropna(subset=[f"{kind}_id"]).drop_duplicates(f"{kind}_id")
        first = dict(zip(known[f"{kind}_id"], known["isic_id"]))
        rows = t[t[c[kind]].isin(first)]
        add(rows, kind, [first[x] for x in rows[c[kind]]])
    rows = t[t["_stem"].isin(set(archive["isic_id"]))]
    add(rows, "image", rows["_stem"].tolist())
    size, confirm = int(o["thumb"]), int(o["confirm"])
    workers = max(1, int(d.get("workers", 1)))
    paths20 = [os.path.join(out, images20[s]) for s in t["_stem"]]
    paths19 = [os.path.join(ref["image_dir"], f"{i}.jpg") for i in ids19]
    absent = [p for p in paths19 if not os.path.exists(p)]
    if absent:
        raise MissingInput(f"[preprocess] isic2020: {len(absent)} of the ISIC 2019 images are not in {ref['image_dir']}, first {absent[0]}")
    a = _thumbs(os.path.join(folder, "thumbs"), "isic2020", t["_stem"].tolist(), paths20, size, workers)
    b = _thumbs(os.path.join(folder, "thumbs"), "isic2019", ids19, paths19, size, workers)
    pairs = _thumb_pairs(a, b, size, float(o["min_thumb_corr"]))
    kept, others, tcorr, corrs = [], [], [], []
    for i, j, k, tc in tqdm(pairs, desc="[preprocess] pairs at full detail", unit="pair"):
        r = float((_unit_rows(_dihedral(_gray(paths20[i], confirm), confirm, k)) @ _unit_rows(_gray(paths19[j], confirm)).T)[0, 0])
        if r >= float(o["min_corr"]):
            kept.append(i)
            others.append(ids19[j])
            tcorr.append(round(tc, 6))
            corrs.append(round(r, 6))
    add(t.iloc[kept], "image", others, tcorr, corrs)
    table = pd.DataFrame(shared, columns=SHARED_COLUMNS).sort_values(["image_name", "match", "isic2019_image"], kind="mergesort")
    write_csv_atomic(table, os.path.join(out, o["shared_out"]))
    patients = set(table["patient_id"])
    left_out = t[t[c["patient"]].isin(patients)]
    summary = {"isic2019_archive_records": int(len(archive)), "isic2019_with_lesion_id": int(archive["lesion_id"].notna().sum()),
               "isic2019_with_patient_id": int(archive["patient_id"].notna().sum()), "thumbnail_pairs": int(len(pairs)),
               "shared_by_lesion": int((table["match"] == "lesion").sum()), "shared_by_patient": int((table["match"] == "patient").sum()),
               "shared_by_image": int((table["match"] == "image").sum()), "patients_left_out": int(len(patients)), "images_left_out": int(len(left_out)),
               "melanoma_images_left_out": int(left_out[c["label"]].astype(str).isin(d["malignant_values"]).sum())}
    return summary


def main_preprocess_download(cfg_path: str, name: str) -> None:
    from config.serde import read_config
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    if name not in NAMES:
        raise ValueError(f"no download {name!r}; the names are {list(NAMES)}")
    d = cfg["downloads"][name]
    adapter = ADAPTERS[d["adapter"]]
    out = preprocessed_folder(cfg, name)
    if os.path.abspath(out).startswith(os.path.abspath(full["datasets_root"]) + os.sep):
        raise ValueError(f"[preprocess] {name}: {out} lies under datasets_root, which this project only reads")
    stage_dir = os.path.join(cfg["outputs"]["staging_dir"], name)
    record = os.path.join(stage_dir, "preprocessed.json")
    version = LNDB_VERSION if d["adapter"] == "lndb" else VERSION
    import PIL
    item_params = {"stage": "preprocess_download", "version": version, "download": name, "settings": _item_settings(d), "pillow": PIL.__version__}
    params = {**item_params, "settings": _settings(d)}
    if d.get("overlap"):
        from data_loader.build_utils import file_signature, tree_signature
        ref = cfg["datasets"]["isic2019"]
        params["overlap"] = {"version": OVERLAP_VERSION, "table": file_signature(ref["groundtruth_csv"]), "images": tree_signature(ref["image_dir"])}
    status = status_path(cfg, "preprocess_download")

    def build() -> None:
        sources = [RawSource(p) for p in _raw_paths(cfg, d)]
        for f in d.get("copy_files", []):
            if not os.path.isfile(os.path.join(cfg["downloads"]["dataprep_dir"], f)):
                raise MissingInput(f"[preprocess] {name}: {f} is not in {cfg['downloads']['dataprep_dir']}")
        items = [dict(it, part=i) for i, s in enumerate(sources) for it in adapter["items"](s, d)]
        if not items:
            raise ValueError(f"[preprocess] {name}: no item of {d['raw']} matches the pattern of its adapter; check downloads.{name} in config.yaml")
        ids = [it["id"] for it in items]
        if len(set(ids)) != len(ids):
            raise ValueError(f"[preprocess] {name}: {len(ids) - len(set(ids))} item id(s) occur twice in the download")
        if adapter["prepare"] is not None:
            adapter["prepare"](sources, d)
        shard = int(d.get("shard_size", cfg["downloads"]["shard_size"]))
        units = [f"{i:05d}" for i in range(0, len(items), shard)]
        partials = os.path.join(stage_dir, "partials")
        scratch = os.path.join(stage_dir, "tmp")
        shutil.rmtree(scratch, ignore_errors=True)
        os.makedirs(out, exist_ok=True)
        opened = {os.getpid(): sources}

        def own_sources() -> List[RawSource]:
            if os.getpid() not in opened:
                opened[os.getpid()] = [RawSource(p) for p in _raw_paths(cfg, d)]
            return opened[os.getpid()]

        def compute(unit: str) -> List[Dict]:
            from tqdm import tqdm
            srcs = own_sources()
            rows = []
            for it in tqdm(items[int(unit):int(unit) + shard], desc=f"[preprocess] {name} {unit}", unit="item", leave=False):
                rows += adapter["process"](srcs, it, d, out, scratch)
            return rows

        def shards(pending: List[str]) -> None:
            run_units_resumable(partials, name, pending, compute, progress_desc=f"[preprocess] {name}", use_claims=True, status_file=status,
                                build_params={**item_params, "items": len(items)})
        shards([])
        workers = max(1, int(d.get("workers", 1)))
        children = []
        if workers > 1:
            import multiprocessing
            fork = multiprocessing.get_context("fork")
            children = [fork.Process(target=shards, args=(units,), name=f"P {name} worker {k}") for k in range(1, workers)]
            for c in children:
                c.start()
        try:
            shards(units)
        except BaseException:
            for c in children:
                c.terminate()
            raise
        finally:
            for c in children:
                c.join()
        failed = [c.name for c in children if c.exitcode != 0]
        if failed:
            raise RuntimeError(f"[preprocess] {name}: {', '.join(failed)} stopped with an error; their units run again on the next call")
        rows = load_group_rows(partials, name, units)
        lacking = sorted({c for r in rows for c in adapter["columns"] if c not in r})
        if lacking:
            raise ValueError(f"[preprocess] {name}: partial rows lack {lacking}, so they come from older code; raise the version of the adapter")
        index = pd.DataFrame(rows, columns=adapter["columns"])
        if len(index) != len(items):
            raise MissingInput(f"[preprocess] {name}: {len(index)} of {len(items)} items are done")
        write_csv_atomic(index, os.path.join(out, "preprocess_index.csv"))
        for kept in d.get("keep_files", []):
            matches = [(s, n) for s in sources for n in s.names() if n == kept or n.endswith("/" + kept)]
            if len(matches) != 1:
                raise ValueError(f"[preprocess] {name}: the file to keep {kept} matches {len(matches)} members of the download")
            dest = os.path.join(out, os.path.basename(kept))
            tmp = f"{dest}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(matches[0][0].read(matches[0][1]))
            os.replace(tmp, dest)
        for f in d.get("copy_files", []):
            shutil.copyfile(os.path.join(cfg["downloads"]["dataprep_dir"], f), os.path.join(out, os.path.basename(f)))
        overlap = _isic_overlap(full, d, out, stage_dir, index) if d.get("overlap") else {}
        _remove_temp_files(out)
        shutil.rmtree(scratch, ignore_errors=True)
        size = _tree_size_gb(out)
        summary = _summary(index, d)
        report = {"download": name, "version": version, "settings": _settings(d), "raw": d["raw"],
                  "raw_bytes": [os.path.getsize(p.partition("!")[0]) for p in _raw_paths(cfg, d)], "items": len(items), **summary, **overlap, "size_gb": round(size, 3),
                  "expected_gb": d.get("expected_gb"), "target": d["target"]}
        write_json_atomic(os.path.join(out, "preprocess_report.json"), report)
        write_json_atomic(record, report)
        append_status(status, f"P {name}: {len(index)} items, {size:.3f} GB in {out}; it goes to datasets/{d['target']}")
    run_build_units([(f"P__{name}", lambda wait: run_build_unit(cfg, f"P__{name}", record, params, lambda: _preprocessed_valid(out, d), build, wait=wait))],
                    f"[preprocess] {name}")


def _stable(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "big")


def _columns(frame: pd.DataFrame, wanted: Dict[str, str], name: str) -> None:
    missing = {k: v for k, v in wanted.items() if v not in frame.columns}
    if missing:
        raise ValueError(f"{name}: the table has the columns {list(frame.columns)}, not {missing}; set downloads.{name}.columns in config.yaml to the columns found")


def _read_table(path: str, d: Dict) -> pd.DataFrame:
    if path.endswith(".xlsx"):
        return pd.read_excel(path, dtype=str)
    try:
        return pd.read_csv(path, sep=d.get("table_sep", ","), encoding="utf-8-sig", low_memory=False, dtype=str)
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=d.get("table_sep", ","), encoding="latin-1", low_memory=False, dtype=str)


def _lndb_rows(full: Dict, root: str, index: pd.DataFrame) -> pd.DataFrame:
    from data_loader.sources import lidc
    cfg = full[PROJECT]
    lcfg = cfg["datasets"]["lidc"]
    dcfg = {"dir": root, "index_csv": os.path.join(root, "preprocess_index.csv"), "lung_slice_min_mm2": lcfg["lung_slice_min_mm2"],
            "table_area_ratio": lcfg["table_area_ratio"]}
    train = index[(index["kind"] == "volume") & (index["split"] == "train")].sort_values("id", kind="mergesort")
    ev = pd.DataFrame({"case_id": "lndb__" + train["id"], "dataset": "lndb", "key": train["file"], "group_id": train["id"], "split": "train", "partition": "eval",
                       "image_path": cfg["downloads"]["lndb"]["target"] + "/" + train["file"]})
    pos, neg = lidc.finding_pools({}, ev, dcfg)
    rows = pd.concat([pos.assign(label=1), neg.assign(label=0)], ignore_index=True)
    foreign = {i: {int(z) for z in str(f).split(";") if z} for i, f in zip(train["id"], train["foreign_slices"])}
    rows = rows[[int(z) not in foreign[g] for z, g in zip(rows["z"], rows["group_id"])]]
    return rows[["case_id", "image_path", "group_id", "label"]].reset_index(drop=True)


def external_rows(full: Dict, name: str) -> pd.DataFrame:
    cfg = full[PROJECT]
    d = cfg["downloads"][name]
    root = dataset_dir(full, name)
    index_path = os.path.join(root, "preprocess_index.csv")
    if not os.path.exists(index_path):
        raise MissingInput(f"{name}: no preprocess_index.csv in {root}; run main_preprocess_download for {name} and copy {d['folder']} of downloads.preprocessed_dir there")
    index = pd.read_csv(index_path, low_memory=False, dtype=str, keep_default_na=False)
    if name == "lndb":
        return _lndb_rows(full, root, index)
    t = _read_table(os.path.join(root, os.path.basename(d["table"])), d)
    c = d["columns"]
    _columns(t, c, name)
    t = t.assign(_stem=t[c["image"]].map(lambda x: _stem(str(x))), _label=t[c["label"]].astype(str).str.strip())
    t = t[t["_label"].isin(d["malignant_values"] + d["benign_values"])]
    t = t.assign(group_id=t[c["patient"]].astype(str) if "patient" in c else t["_stem"].str.split(d["group_sep"]).str[0])
    if name == "isic2020":
        dup = pd.read_csv(os.path.join(root, os.path.basename(d["duplicates"])), low_memory=False, dtype=str)
        shared = pd.read_csv(os.path.join(root, d["overlap"]["shared_out"]), low_memory=False, dtype=str, keep_default_na=False)
        t = t[~t["_stem"].isin(set(dup["image_name_2"])) & ~t["group_id"].isin(set(shared["patient_id"]))]
    images = dict(zip(index["image"].map(_stem), index["image"]))
    absent = sorted(set(t["_stem"]) - set(images))
    if absent:
        raise ValueError(f"{name}: {len(absent)} labeled image(s) have no preprocessed file, first {absent[0]}")
    return pd.DataFrame({"case_id": [f"{name}__{s}" for s in t["_stem"]], "image_path": [f"{d['target']}/{images[s]}" for s in t["_stem"]],
                         "group_id": t["group_id"].to_numpy(), "label": t["_label"].isin(d["malignant_values"]).astype(int).to_numpy()})


def build_new_external(full: Dict, set_name: str, spec: Dict) -> pd.DataFrame:
    cfg = full[PROJECT]
    ne = cfg["new_externals"]
    rows = external_rows(full, spec["download"])
    cap = int(ne["group_cap"])
    pos = rows[rows["label"] == 1].sort_values("case_id", kind="mergesort").reset_index(drop=True)
    neg = rows[rows["label"] == 0].sort_values("case_id", kind="mergesort").reset_index(drop=True)
    n = min(int(ne["n_per_class"]), capped_count(cap_keys(pos), cap), capped_count(cap_keys(neg), cap))
    if n < 1:
        raise ValueError(f"{set_name}: {len(pos)} positive and {len(neg)} negative images leave no question")
    rng = np.random.default_rng([0, _stable(set_name)])
    q = pd.concat([draw_capped(pos, n, cap, rng), draw_capped(neg, n, cap, rng)], ignore_index=True)
    return pd.DataFrame({"question_id": [f"{set_name}__{spec['finding']}__{c}" for c in q["case_id"]], "modality": spec["modality"], "finding": spec["finding"],
                         "display": spec["display"], "noun": spec["noun"], "template": "presence", "dataset": spec["download"], "case_id": q["case_id"],
                         "group_id": q["group_id"], "partition": "eval", "label": q["label"].astype(int), "image_path": q["image_path"],
                         "input_size": int(spec["input_size"]), "render": spec["render"]})


def main_build_new_externals(cfg_path: str) -> None:
    from config.serde import read_config
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    attempts, skipped = [], []
    for set_name, spec in cfg["new_externals"]["sets"].items():
        path = new_manifest_csv(cfg, set_name)
        d = cfg["downloads"][spec["download"]]
        root = dataset_dir(full, spec["download"])
        params = {"stage": "new_externals", "version": NEW_EXTERNALS_VERSION, "set": set_name, "spec": spec, "index": digest_file(os.path.join(root, "preprocess_index.csv")),
                  "report": digest_file(os.path.join(root, "preprocess_report.json")),
                  "table": digest_file(os.path.join(root, os.path.basename(d.get("table", "")))) if d.get("table") else None,
                  **({"shared": digest_file(os.path.join(root, d["overlap"]["shared_out"]))} if d.get("overlap") else {}),
                  "n_per_class": int(cfg["new_externals"]["n_per_class"]), "group_cap": int(cfg["new_externals"]["group_cap"])}

        def attempt(wait, set_name=set_name, spec=spec, path=path, params=params):
            return run_build_unit(cfg, f"new_externals__{set_name}", path, params, lambda: os.path.exists(path),
                                  lambda: write_csv_atomic(build_new_external(full, set_name, spec), path), wait=wait)
        attempts.append((f"new_externals__{set_name}", attempt))
    from data_loader.dev_sets import _skipping
    run_build_units([(t, _skipping(a, t, skipped)) for t, a in attempts], "[new_externals]")
    if skipped:
        raise MissingInput(f"{len(skipped)} new external set(s) wait for their downloads, first {skipped[0]}")


def read_new_manifest(cfg: Dict, set_name: str) -> pd.DataFrame:
    path = new_manifest_csv(cfg, set_name)
    if read_build_params(path) is None:
        raise MissingInput(f"no question set {set_name}; run main_build_new_externals")
    return pd.read_csv(path, low_memory=False, keep_default_na=False, dtype={"question_id": str, "case_id": str, "group_id": str, "image_path": str})
