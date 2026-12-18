"""Predict signed disparity from rectified pairs."""

import argparse
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import torch

from hpa.data import StereoPairs, WHUPairs
from hpa.network import build_stereo
from hpa.settings import BEST, DEFAULT, load_settings, restore_weights


@torch.no_grad()
def predict_pairs():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=DEFAULT)
    p.add_argument("--weights", default=BEST)
    p.add_argument("--output", type=Path, default=Path("predictions"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", nargs=2, metavar=("LEFT", "RIGHT"))
    group.add_argument("--root", help="WHU root with labeled test split")
    args = p.parse_args()
    cfg = load_settings(args.config)
    if args.input:
        left, right = [sorted(glob(s)) for s in args.input]
        if not left or len(left) != len(right):
            p.error("Expected matching, nonempty left and right file lists")
        pairs = StereoPairs()
        pairs.image_list = list(zip(left, right))
        pairs.extra_info = [Path(s).stem for s in left]
    else:
        pairs = WHUPairs(root=args.root, split="test")
    pairs.is_test = True
    net, _ = build_stereo(cfg)
    restore_weights(net, args.weights)
    net.to(args.device).eval()
    args.output.mkdir(exist_ok=True, parents=True)
    for i in range(len(pairs)):
        sample = pairs[i]
        if sample["img1"].shape != sample["img2"].shape:
            raise ValueError(f"Mismatched pair: {pairs.image_list[i]}")
        batch = {k: sample[k][None] for k in ("img1", "img2")}
        disp = net(batch)["disp"][0].cpu().numpy()
        stem = f"{i:05d}_{Path(sample['meta']).name}"
        np.save(args.output / (stem + ".npy"), disp)
        scaled = (disp - cfg.DPN.MIN_DISP) / (cfg.DPN.MAX_DISP - cfg.DPN.MIN_DISP)
        preview = cv2.applyColorMap(
            (255 * scaled.clip(0, 1)).astype("uint8"), cv2.COLORMAP_TURBO
        )
        if not cv2.imwrite(str(args.output / (stem + ".png")), preview):
            raise IOError(stem)
        print(stem, disp.shape)


if __name__ == "__main__":
    predict_pairs()
