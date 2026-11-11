"""Shared setup for the tests.

Run from the repo root:
    HEATFORMER_ROOT_DIR=$PWD HEATFORMER_BASE_DATA_DIR=<dir with SMPL files> \
        python -m unittest discover -s tests -v
Optional:
    BADMINTON_CROPS_ROOT   real badminton crops (otherwise random data is used)
    HEATFORMER_CKPT        HeatFormer checkpoint (otherwise random weights; the loading test is skipped)
"""
import copy
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('HEATFORMER_ROOT_DIR', REPO)

import torch  # noqa: E402

from lib.core.config import update_cfg  # noqa: E402

CFG_FILE = os.path.join(REPO, 'asset', 'train_badminton_temporal.yaml')
HAS_DATA = bool(os.environ.get('BADMINTON_CROPS_ROOT'))
HAS_CKPT = bool(os.environ.get('HEATFORMER_CKPT'))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def get_cfg(**overrides):
    """Example config; falls back to random data when BADMINTON_CROPS_ROOT is not set.
    overrides: e.g. get_cfg(**{'MODEL.TEMPORAL.SEQ_LEN': 4})"""
    cfg = update_cfg(CFG_FILE)
    cfg.DEVICE = DEVICE
    cfg.DATASET.BADMINTON_FAKE = not HAS_DATA
    for k, v in overrides.items():
        cfg.merge_from_list([k, v])
    return cfg


def to_device(x, device=DEVICE):
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x.float().to(device) if torch.is_tensor(x) else x


def clone(x):
    return copy.deepcopy(x)
