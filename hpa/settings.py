from pathlib import Path

import torch
import yaml
from yacs.config import CfgNode

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "whu.yaml"
BEST = ROOT / "checkpoints/whu_stereo_great_s2m2_modal_v4_ft10k/checkpoint_best.pth"


def load_settings(path=DEFAULT, overrides=()):
    cfg = CfgNode(yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")))
    cfg.merge_from_list(list(overrides))
    cfg.freeze()
    return cfg


def restore_weights(net, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("model", state), strict=True)
    return state
