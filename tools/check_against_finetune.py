"""
Check that this repo's baseline pipeline reproduces the validation numbers of an earlier
badminton fine-tune run (same data, same held-out rallies, same model, same metric).

    python tools/check_against_finetune.py --gpu 0 \
        --run /path/to/heatformer_finetune/runs/ft_B_1103_v1

It validates configs/badminton_baseline.yaml twice on the val split:
  1. with the official checkpoint only          -> compare with the 'val,0,...' row of <run>/log.csv
  2. with <run>/best.pth loaded on top of it    -> compare with the row of the step stored in best.pth
"""
import argparse
import csv
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('HEATFORMER_ROOT_DIR', REPO)

import torch  # noqa: E402

from infer_badminton import load_weights  # noqa: E402
from lib.core.config import update_cfg  # noqa: E402
from lib.models.build import build_heatformer  # noqa: E402
from lib.utils.gpu import select_gpu  # noqa: E402
from train_badminton import build_loaders, validate  # noqa: E402

KEYS = ('mpjpe_mm', 'pa_mpjpe_mm', 'mpvpe_mm')


def logged(run, step):
    """Validation metrics of one step from <run>/log.csv."""
    with open(os.path.join(run, 'log.csv')) as f:
        for row in csv.reader(f):
            if row[0] == 'val' and int(row[1]) == step:
                return {k: float(v) for k, v in (c.split('=') for c in row[2:]) if k in KEYS}
    raise KeyError(f'no validation row for step {step} in {run}/log.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg', default=os.path.join(REPO, 'configs', 'badminton_baseline.yaml'))
    ap.add_argument('--run', required=True, help='run directory of the earlier fine-tune (log.csv, best.pth)')
    ap.add_argument('--gpu', type=int)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--tol', type=float, default=0.05, help='largest accepted difference in mm')
    args = ap.parse_args()

    cfg = update_cfg(args.cfg)
    if cfg.DEVICE == 'cuda':
        print(f'GPU {select_gpu(args.gpu)}', flush=True)
    model = build_heatformer(cfg)
    _, val_loader = build_loaders(cfg, 0, args.workers, 0)
    print(f'val samples: {len(val_loader.dataset)}', flush=True)

    best_step = int(torch.load(os.path.join(args.run, 'best.pth'), map_location='cpu')['step'])
    ok = True
    for name, step in (('official checkpoint', 0), (f'best.pth (step {best_step})', best_step)):
        if step:
            print(f'loaded {load_weights(model, os.path.join(args.run, "best.pth"))} tensors from best.pth', flush=True)
        new, old = validate(model, cfg, val_loader), logged(args.run, step)
        diff = max(abs(new[k] - old[k]) for k in KEYS)
        ok &= diff <= args.tol
        print(f'{name}:', flush=True)
        for k in KEYS:
            print(f'  {k:13s} this repo {new[k]:8.3f}   earlier run {old[k]:8.3f}   diff {new[k] - old[k]:+.3f}', flush=True)
        print(f'  bodies {new["bodies"]}   max diff {diff:.3f} mm   {"OK" if diff <= args.tol else "MISMATCH"}', flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
