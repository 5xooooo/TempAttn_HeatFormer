"""Shared setup for the tests.

Run from the repo root, on one free GPU (nvidia-smi numbering):
    CUDA_VISIBLE_DEVICES=<gpu> HEATFORMER_ROOT_DIR=$PWD HEATFORMER_BASE_DATA_DIR=<dir with SMPL files> \
        python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES='' runs everything on the CPU.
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

# Same rule as the entry points: never fall back to GPU 0 unnoticed on a shared machine.
if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    raise SystemExit('Choose a GPU for the tests: CUDA_VISIBLE_DEVICES=N python -m unittest discover -s tests '
                     "(CUDA_VISIBLE_DEVICES='' runs on the CPU).")
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'

import torch  # noqa: E402

from lib.core.config import update_cfg  # noqa: E402

CFG_FILE = os.path.join(REPO, 'configs', 'badminton_temporal.yaml')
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
