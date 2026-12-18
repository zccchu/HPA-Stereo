from os.path import splitext

import cv2
import numpy as np
import torch.nn.functional as F
from PIL import Image

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)


def read_png_disparity(filename):
    disp = cv2.imread(filename, cv2.IMREAD_ANYDEPTH) / 256.0
    # Keep negative disparities while preserving the existing convention that
    # zero and the -999 no-data sentinel are invalid.
    valid = np.isfinite(disp) & (disp != 0.0) & (disp != -999.0)
    return disp, valid


def read_tiff_disparity(filename):
    arr = np.array(Image.open(filename))
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.uint16:
        disp = arr.astype(np.float32) / 256.0
    else:
        disp = arr.astype(np.float32)
    # WHU/RSMT can contain valid negative disparities; zero and -999 are
    # reserved for invalid/no-data pixels.
    valid = np.isfinite(disp) & (disp != 0.0) & (disp != -999.0)
    return disp, valid


def read_whu_disparity(filename):
    ext = splitext(filename)[-1].lower()
    if ext in (".tif", ".tiff"):
        return read_tiff_disparity(filename)
    return read_png_disparity(filename)


def open_image(file_name):
    ext = splitext(file_name)[-1].lower()
    if ext in (".png", ".jpeg", ".ppm", ".jpg", ".tif", ".tiff"):
        return Image.open(file_name)
    raise ValueError(f"Unsupported image: {file_name}")


class StereoPadding:
    """Pad images so their spatial sizes are divisible by the model stride."""

    def __init__(self, dims, mode="proposal", divis_by=8):
        self.ht, self.wd = dims[-2:]
        pad_ht = (((self.ht // divis_by) + 1) * divis_by - self.ht) % divis_by
        pad_wd = (((self.wd // divis_by) + 1) * divis_by - self.wd) % divis_by
        if mode == "proposal":
            self._pad = [0, pad_wd, 0, pad_ht]
        else:
            self._pad = [
                pad_wd // 2,
                pad_wd - pad_wd // 2,
                pad_ht // 2,
                pad_ht - pad_ht // 2,
            ]

    def pad(self, *inputs):
        assert all(x.ndim == 4 for x in inputs)
        return [F.pad(x, self._pad, mode="replicate") for x in inputs]

    def unpad(self, x):
        assert x.ndim == 4
        ht, wd = x.shape[-2:]
        c = [self._pad[2], ht - self._pad[3], self._pad[0], wd - self._pad[1]]
        return x[..., c[0] : c[1], c[2] : c[3]]
