# Data loading for the HPA-Stereo WHU remote-sensing stereo release.

import logging
import os
import os.path as osp
import random
import re
from glob import glob

import numpy as np
import torch
import torch.utils.data as data

from . import frames as frame_utils
from .augment import WHUAugmentation


def scene_names(filename):
    with open(filename) as fp:
        return [line.rstrip() for line in fp.readlines()]


class StereoPairs(data.Dataset):
    def __init__(self, aug_params=None, reader=None):
        self.augmentor = None
        if aug_params is not None and "crop_size" in aug_params:
            self.augmentor = WHUAugmentation(**aug_params)

        self.disparity_reader = frame_utils.open_image if reader is None else reader
        self.is_test = False
        self.init_seed = False
        self.disparity_list = []
        self.image_list = []
        self.extra_info = []

    def __getitem__(self, index):
        if self.is_test:
            img1, img2 = self._read_pair(index)
            return {
                "img1": torch.from_numpy(img1).permute(2, 0, 1).float(),
                "img2": torch.from_numpy(img2).permute(2, 0, 1).float(),
                "meta": self.extra_info[index],
            }

        if not self.init_seed:
            worker_info = torch.utils.data.get_worker_info()
            initial_seed = torch.initial_seed() % 2**31
            if worker_info is not None:
                seed = initial_seed + worker_info.id
                np.random.seed(seed)
                torch.manual_seed(seed)
                random.seed(seed)
                self.init_seed = True

        index = index % len(self.image_list)
        disp = self.disparity_reader(self.disparity_list[index])
        if isinstance(disp, tuple):
            disp, valid = disp
        else:
            valid = disp < 512

        img1, img2 = self._read_pair(index)
        disp = np.array(disp).astype(np.float32)
        flow = np.stack([disp, np.zeros_like(disp)], axis=-1)

        if self.augmentor is not None:
            img1, img2, flow, valid = self.augmentor(img1, img2, flow, valid)

        sample = {
            "img1": torch.from_numpy(img1).permute(2, 0, 1).float(),
            "img2": torch.from_numpy(img2).permute(2, 0, 1).float(),
            "disp": torch.from_numpy(flow).permute(2, 0, 1).float()[0],
            "valid": torch.from_numpy(valid),
            "meta": self.extra_info[index],
        }
        return sample

    def _read_pair(self, index):
        img1 = np.array(frame_utils.open_image(self.image_list[index][0]))
        img2 = np.array(frame_utils.open_image(self.image_list[index][1]))
        img1, img2 = img1.astype(np.uint8), img2.astype(np.uint8)

        def as_rgb(image):
            if image.ndim == 2:
                return np.tile(image[..., None], (1, 1, 3))
            return image[..., :3]

        return as_rgb(img1), as_rgb(img2)

    def __len__(self):
        return len(self.image_list)


class WHUPairs(StereoPairs):
    """WHU Stereo loader for the flat RSMT layout and scene-folder layout."""

    _LEFT_NAME_RE = re.compile(r"^(.+)_left_(.+)\.(tif|tiff|png)$", re.I)

    def __init__(
        self,
        aug_params=None,
        root="datasets/WHU_stereo",
        split="train",
        index_file=None,
    ):
        super().__init__(aug_params, reader=frame_utils.read_whu_disparity)
        assert osp.isdir(root), f"WHU root not found: {root}"
        if split not in ("train", "test"):
            raise ValueError(split)
        subset = split
        flat_lr = osp.join(root, subset, "left_right")
        if osp.isdir(flat_lr):
            self._index_flat(root, subset)
            layout = "flat"
        else:
            self._index_scenes(root, subset, index_file)
            layout = "scene"
        assert self.image_list, (
            f"No complete WHU stereo pairs found for split={split} under {root}"
        )
        logging.info(
            "WHUStereo split=%s layout=%s: %d pairs",
            split,
            layout,
            len(self.image_list),
        )

    @staticmethod
    def _locate_label(disp_dir, prefix, idx):
        for ext in ("tif", "tiff", "png"):
            cand = osp.join(disp_dir, f"{prefix}_disparity_{idx}.{ext}")
            if osp.isfile(cand):
                return cand
        return None

    def _index_flat(self, root, subset):
        lr_dir = osp.join(root, subset, "left_right")
        disp_dir = osp.join(root, subset, "disparity")
        self._index_pairs(lr_dir, disp_dir)

    def _index_pairs(self, lr_dir, disp_dir):
        assert osp.isdir(lr_dir), f"WHU flat layout missing image dir: {lr_dir}"
        assert osp.isdir(disp_dir), f"WHU flat layout missing disparity dir: {disp_dir}"
        for lf in sorted(glob(osp.join(lr_dir, "*"))):
            match = self._LEFT_NAME_RE.match(osp.basename(lf))
            if match is None:
                continue
            prefix, idx, ext = match.group(1), match.group(2), match.group(3)
            rf = osp.join(lr_dir, f"{prefix}_right_{idx}.{ext}")
            df = self._locate_label(disp_dir, prefix, idx)
            if osp.isfile(rf) and df is not None:
                self.image_list.append([lf, rf])
                self.disparity_list.append(df)
                self.extra_info.append(f"{prefix}_left_{idx}")

    def _index_scenes(self, root, subset, index_file):
        idx_path = osp.join(root, index_file or f"{subset}_index.txt")
        if osp.isfile(idx_path):
            scenes = [
                ln.strip()
                for ln in scene_names(idx_path)
                if ln.strip() and not ln.startswith("#")
            ]
        else:
            subset_root = osp.join(root, subset)
            scenes = sorted(
                d
                for d in os.listdir(subset_root)
                if osp.isdir(osp.join(subset_root, d))
            )
            logging.warning(
                "WHUStereo: index file %s not found, using all scenes under %s",
                idx_path,
                subset,
            )

        for scene in scenes:
            scene_root = osp.join(root, subset, scene)
            left_dir = osp.join(scene_root, "Left")
            if not osp.isdir(left_dir):
                continue
            for lf in sorted(glob(osp.join(left_dir, "*.png"))):
                base = osp.basename(lf)
                rf = osp.join(scene_root, "Right", base)
                df = osp.join(scene_root, "Disparity", base)
                if osp.isfile(rf) and osp.isfile(df):
                    self.image_list.append([lf, rf])
                    self.disparity_list.append(df)
                    self.extra_info.append(f"{scene}/{base}")


def training_set(cfg):
    crop_size = cfg.DATASETS.CROP_SIZE
    spatial_scale = cfg.DATASETS.SPATIAL_SCALE
    random_crop = getattr(cfg.DATASETS, "WHU_RANDOM_CROP", None)
    if random_crop is None:
        random_crop = getattr(cfg.DATASETS, "RANDOM_CROP", True)
    spatial_crop = getattr(cfg.DATASETS, "WHU_SPATIAL_CROP", None)
    if spatial_crop is None:
        spatial_crop = getattr(cfg.DATASETS, "SPATIAL_CROP", True)
    aug_params = {
        "crop_size": list(crop_size),
        "min_scale": spatial_scale[0],
        "max_scale": spatial_scale[1],
        "random_crop": random_crop,
        "spatial_crop": spatial_crop,
    }
    if cfg.DATASETS.SATURATION_RANGE is not None:
        aug_params["saturation_range"] = cfg.DATASETS.SATURATION_RANGE
    if cfg.DATASETS.IMG_GAMMA is not None:
        aug_params["gamma"] = cfg.DATASETS.IMG_GAMMA

    return WHUPairs(aug_params, root=cfg.DATASETS.WHU_ROOT, split="train")
