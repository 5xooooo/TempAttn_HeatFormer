"""
Smoke run: a few training iterations through lib/core/trainer.py, then sequence inference.

    python tools/smoke_temporal.py --seq_len 8 --iters 50 --gpu <one free gpu>

Checks that the loss stays finite and that the temporal weights move, measures time per
iteration and peak GPU memory, and writes everything to <out>/T<seq_len>/:
    train.json            losses, timing, memory, how much each temporal tensor changed
    trained_params.pth    the tensors that changed during the run (for infer_badminton.py --weights)
    infer/<match>/<rally>_<player>.npz   predictions (format: infer_badminton.py)
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('HEATFORMER_ROOT_DIR', REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from infer_badminton import infer_dataset, pick_rallies, save_results  # noqa: E402
from lib.core.config import update_cfg  # noqa: E402
from lib.utils.gpu import select_gpu  # noqa: E402
from lib.core.trainer import Trainer  # noqa: E402
from lib.dataset.badminton_sequence import build_badminton_sequence_dataset  # noqa: E402
from lib.models.build import build_heatformer  # noqa: E402
from lib.utils.utils import get_optimizer  # noqa: E402

MAX_ITERS, MAX_RALLIES = 50, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=os.path.join(REPO, 'configs', 'badminton_temporal.yaml'))
    ap.add_argument('--seq_len', type=int, default=8)
    ap.add_argument('--gpu', type=int, help='GPU number as shown by nvidia-smi; required unless CUDA_VISIBLE_DEVICES is set')
    ap.add_argument('--iters', type=int, default=MAX_ITERS)
    ap.add_argument('--infer_rallies', type=int, default=MAX_RALLIES, help='0 = skip inference')
    ap.add_argument('--infer_split', default='test')
    ap.add_argument('--out', default=os.path.join(REPO, 'outputs', 'smoke'))
    ap.add_argument('opts', nargs='*', help='config overrides')
    args = ap.parse_args()
    assert 0 < args.iters <= MAX_ITERS and args.infer_rallies <= MAX_RALLIES, 'this is a smoke run'

    cfg = update_cfg(args.cfg)
    cfg.merge_from_list(['MODEL.TEMPORAL.SEQ_LEN', args.seq_len, 'TRAIN.BATCH_SIZE', 1, 'LOGDIR', ''] + args.opts)
    if cfg.DEVICE == 'cuda':
        print(f'GPU {select_gpu(args.gpu)}', flush=True)
    out_dir = os.path.join(args.out, f'T{args.seq_len}')
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.SEED_VALUE)
    np.random.seed(cfg.SEED_VALUE)

    model = build_heatformer(cfg)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_db = build_badminton_sequence_dataset(cfg, 'train')
    pick = np.linspace(0, len(train_db) - 1, args.iters).round().astype(int).tolist()
    loader = DataLoader(Subset(train_db, pick), batch_size=1, shuffle=False, num_workers=cfg.NUM_WORKERS)
    V = len(cfg.DATASET.USE_VIEWS)
    print(f'{len(train_db)} training windows, using {len(pick)}; T={args.seq_len}, V={V}, '
          f'{args.seq_len * V} images per iteration', flush=True)

    # record the loss of every iteration without touching the Trainer: same sum as Trainer.train
    losses, stamps = [], []
    calculate_loss = model.calculate_loss

    def recording_loss(preds_all, target):
        d = calculate_loss(preds_all, target)
        total = sum(float(v) for v in d.values()) + sum(float(p['loss_heatmap']) for p in preds_all)
        losses.append(total)
        stamps.append(time.time())
        return d
    model.calculate_loss = recording_loss

    optimizer = get_optimizer(model=model, optim_type=cfg.TRAIN.OPTIM, lr=cfg.TRAIN.LR, weight_decay=cfg.TRAIN.WD)
    trainer = Trainer(cfg=cfg, train_loader=loader, valid_loader=loader, model=model, discriminator=None,
                      optimizer=optimizer, optimizer_disc=None, epoch=1, device=cfg.DEVICE, logdir='')
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train(0)
    torch.cuda.synchronize()
    train_time = time.time() - t0
    model.calculate_loss = calculate_loss

    after = model.state_dict()
    changed = {k: v.detach().cpu() for k, v in after.items() if not torch.equal(v.cpu(), before[k])}
    temporal_change = {k: float((after[k].cpu() - before[k]).abs().max()) for k in after if k.startswith('temporal.')}
    steady = np.diff(stamps)[1:] if len(stamps) > 2 else np.diff(stamps)
    summary = {
        'seq_len': args.seq_len, 'views': V, 'iters': len(losses),
        'loss_first': losses[0], 'loss_last': losses[-1], 'loss_all': losses,
        'loss_finite': bool(np.isfinite(losses).all()),
        'sec_per_iter_mean': train_time / len(losses),
        'sec_per_iter_median_after_warmup': float(np.median(steady)) if len(steady) else None,
        'train_peak_allocated_gb': torch.cuda.max_memory_allocated() / 2 ** 30,
        'train_peak_reserved_gb': torch.cuda.max_memory_reserved() / 2 ** 30,
        'temporal_max_abs_change': temporal_change,
        'temporal_all_updated': all(v > 0 for v in temporal_change.values()),
        'changed_module_prefixes': sorted({k.split('.')[0] for k in changed}),
        'gpu': torch.cuda.get_device_name(),
    }
    torch.save(changed, os.path.join(out_dir, 'trained_params.pth'))

    if args.infer_rallies > 0:
        rallies = pick_rallies(cfg, args.infer_split, args.infer_rallies)
        infer_db = build_badminton_sequence_dataset(cfg, args.infer_split, rallies=rallies, cover_tail=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        final = infer_dataset(model, infer_db, cfg.DEVICE)
        torch.cuda.synchronize()
        summary.update({
            'infer_rallies': rallies, 'infer_windows': len(infer_db),
            'infer_sec_per_window': (time.time() - t0) / len(infer_db),
            'infer_peak_allocated_gb': torch.cuda.max_memory_allocated() / 2 ** 30,
            'infer_files': save_results(final, os.path.join(out_dir, 'infer')),
            'infer_mpjpe_mm': float(np.mean([r['mpjpe_mm'].mean() for r in final.values()])),
            'infer_pa_mpjpe_mm': float(np.mean([r['pa_mpjpe_mm'].mean() for r in final.values()])),
        })

    with open(os.path.join(out_dir, 'train.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != 'loss_all'}, indent=2))
    assert summary['loss_finite'], 'loss became non-finite'
    assert summary['temporal_all_updated'], 'some temporal weights did not change'
    print('SMOKE RUN OK')


if __name__ == '__main__':
    main()
