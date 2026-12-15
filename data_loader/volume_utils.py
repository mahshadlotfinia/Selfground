"""
data_loader/volume_utils.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import os
import uuid

import numpy as np


def window_to_uint8(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    lo, hi = center - width / 2.0, center + width / 2.0
    return np.rint((np.clip(hu.astype(np.float32), lo, hi) - lo) / (hi - lo) * 255.0).astype(np.uint8)


def largest_component_3d(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros(mask.shape, dtype=bool)
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def fill_holes_per_slice(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    return np.stack([ndimage.binary_fill_holes(s) for s in mask])


def lung_mask(hu: np.ndarray, body_min: float = -500.0, lung_max: float = -400.0) -> np.ndarray:
    body = fill_holes_per_slice(largest_component_3d(hu > body_min))
    return body & (hu < lung_max)


def write_nifti_like(arr: np.ndarray, reference, path: str) -> None:
    import SimpleITK as sitk
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(reference)
    tmp = f"{path[:-len('.nii.gz')]}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.nii.gz"
    try:
        sitk.WriteImage(img, tmp, useCompression=True)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
