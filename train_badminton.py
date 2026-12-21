"""
Train on the badminton data, with or without temporal attention, from the official checkpoint.

    export HEATFORMER_ROOT_DIR=$PWD HEATFORMER_BASE_DATA_DIR=... BADMINTON_CROPS_ROOT=... HEATFORMER_CKPT=...
    python train_badminton.py --cfg configs/badminton_temporal.yaml --name temporal_v1 --gpu 0
    python train_badminton.py --cfg configs/badminton_baseline.yaml --name baseline_v1 --gpu 0

--gpu takes the nvidia-smi number of one free GPU; without it CUDA_VISIBLE_DEVICES must be set.

Config overrides go last, e.g. `... --name t10 MODEL.TEMPORAL.SEQ_LEN 10`.

What it does
- model = lib/models/build.build_heatformer(cfg): HeatFormerTemporal when MODEL.TEMPORAL.ENABLE,
  else the unmodified HeatFormer; the official checkpoint is loaded first (MODEL.PRETRAINED / HEATFORMER_CKPT).
- Trained parameters: the ones the official code trains (Decoder, pos_embed, decpose_smpl, decshape_smpl)
  plus the temporal module. fuser / img_backbone / GCEstimator (and the HeatEncoder while
  MODEL.VIT.HM_PRETRAINED is set) are frozen and kept in eval mode.
- Loss: the same sum as lib/core/trainer.py (3D, 2D, global orient, body pose, beta, heatmap, verts);
  the adversarial term is left out (LOSS.ADVERSARIAL is 0 in the badminton configs).
- LOSS.SMOOTH > 0 (sequence batches, T >= 3): + L1 between predicted and ground-truth acceleration of
  the root-relative 3D joints (final iteration, every view), see smooth_loss.
- TRAIN.VIEW_DROPOUT.PROB > 0: with that probability a training batch loses TRAIN.VIEW_DROPOUT.NUM
  random cameras for all its frames, before the fuser (lib/utils/view_dropout.py). Validation keeps all.
- Counts steps, not epochs. Validates every --val_every steps on at most --val_max samples of the
  val split, writes outputs/runs/<name>/{log.csv, last.pth, best.pth}. Checkpoints hold only the
  trained tensors under 'model' (load them with infer_badminton.py --weights).
"""
import argparse
import csv
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
os.environ.setdefault('HEATFORMER_ROOT_DIR', REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from lib.core.config import update_cfg  # noqa: E402
from lib.utils.gpu import select_gpu  # noqa: E402
from lib.dataset.badminton import build_badminton_dataset  # noqa: E402
from lib.dataset.badminton_sequence import build_badminton_sequence_dataset, use_sequences  # noqa: E402
from lib.models.build import build_heatformer  # noqa: E402
from lib.utils.eval_utils import batch_compute_similarity_transform_torch  # noqa: E402
from lib.utils.temporal_utils import fold_time  # noqa: E402
from lib.utils.utils import move_dict_to_device  # noqa: E402
from lib.utils.view_dropout import n_views, sample_dropout, select_views  # noqa: E402

FROZEN = ('fuser', 'img_backbone', 'GCEstimator')


def frozen_modules(model):
    if hasattr(model, 'frozen_modules'):      # HeatFormerTemporal: depends on TRAIN_GCESTIMATOR
        return model.frozen_modules()
    names = list(FROZEN)
    if not model.fuse_encoder_train:
        names.append('fuse_encoder')
    return names


def set_train_mode(model):
    model.train()
    for name in frozen_modules(model):
        getattr(model, name).eval()


def trainable_parameters(model):
    # 'smpl.' = the smplx layer's placeholder parameters (never used: pose and shape are passed in)
    skip = tuple(n + '.' for n in frozen_modules(model)) + ('smpl.',)
    if not getattr(getattr(model, 'temporal', None), 'enable', True):
        skip += ('temporal.',)                # attention switched off: nothing to train there
    return [(n, p) for n, p in model.named_parameters() if not n.startswith(skip)]


def forward(model, cfg, target, rng=None):
    """Move to the device, fold the time axis if needed, (training: view dropout,) run the model.

    rng: numpy Generator for TRAIN.VIEW_DROPOUT; None (validation) = never drop cameras.
    Returns (preds_all, target, T) with T = 1 for single-frame batches.
    """
    move_dict_to_device(target, cfg.DEVICE)
    T = 1
    if use_sequences(cfg):
        target, T = fold_time(target)
    if rng is not None:
        vd = cfg.TRAIN.VIEW_DROPOUT
        keep = sample_dropout(n_views(target), vd.PROB, vd.NUM, rng)
        if keep is not None:
            target = select_views(target, keep)
    preds_all = model(target, seq_len=T) if use_sequences(cfg) else model(target)
    return preds_all, target, T


def smooth_loss(preds, target, T):
    """L1 between predicted and ground-truth acceleration of the root-relative 3D joints.

    Acceleration = second difference over consecutive frames of a window, x[t+1] - 2 x[t] + x[t-1],
    in metres per frame step squared. Comparing with the ground-truth acceleration (instead of pushing
    the predicted acceleration to 0) keeps real fast motion such as a smash, and only penalises jitter.
    preds rows are ordered (b t v) and target['c_3d'] is (B*T, V, 17, 3).
    """
    V = target['c_3d'].shape[1]
    pj = preds['regress_joints'].reshape(-1, T, V, 17, 3)
    gj = target['c_3d'].reshape(-1, T, V, 17, 3)
    pj, gj = pj - pj[..., :1, :], gj - gj[..., :1, :]

    def accel(x):
        return x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]

    return (accel(pj) - accel(gj)).abs().mean()


def compute_loss(model, cfg, preds_all, target, T=1):
    """Same composition as lib/core/trainer.py (without the adversarial term), plus LOSS.SMOOTH."""
    d = model.calculate_loss(preds_all, target)
    parts = {k[5:]: v for k, v in d.items() if k in ('loss_reg', 'loss_2d', 'loss_global_orient', 'loss_body_pose', 'loss_beta')}
    if cfg.LOSS.HEATMAP:
        for i, p in enumerate(preds_all):
            parts[f'heatmap{i + 1}'] = p['loss_heatmap']
    if cfg.LOSS.VERTS > 0:
        parts['verts'] = d['loss_verts']
    if cfg.LOSS.NORMAL_VECTOR > 0:
        parts['normal'] = d['loss_nv']
    if cfg.LOSS.SMOOTH > 0 and T >= 3:
        parts['smooth'] = cfg.LOSS.SMOOTH * smooth_loss(preds_all[-1], target, T)
    return sum(parts.values()), {k: float(v) for k, v in parts.items()}


@torch.no_grad()
def validate(model, cfg, loader):
    """Root-relative MPJPE / PA-MPJPE / MPVPE (mm) over every frame and view, final iteration."""
    model.eval()
    sums, n = torch.zeros(3, dtype=torch.float64), 0
    for target in loader:
        preds_all, target, _ = forward(model, cfg, target)
        preds = preds_all[-1]
        pj = preds['regress_joints']
        gj = target['c_3d'].reshape(-1, 17, 3)
        pj, gj = pj - pj[:, :1], gj - gj[:, :1]
        pv = preds['verts']
        gv = target['verts'].reshape(-1, 6890, 3)
        pv, gv = pv - pv[:, :1], gv - gv[:, :1]
        sums += torch.stack([
            (pj - gj).norm(dim=-1).mean(-1).sum(),
            (batch_compute_similarity_transform_torch(pj, gj) - gj).norm(dim=-1).mean(-1).sum(),
            (pv - gv).norm(dim=-1).mean(-1).sum(),
        ]).double().cpu()
        n += pj.shape[0]
    set_train_mode(model)
    m = (sums / max(n, 1) * 1000).tolist()
    return {'mpjpe_mm': m[0], 'pa_mpjpe_mm': m[1], 'mpvpe_mm': m[2], 'bodies': n}


def build_loaders(cfg, val_max, workers, seed):
    build = build_badminton_sequence_dataset if use_sequences(cfg) else build_badminton_dataset
    train_db, val_db = build(cfg, 'train', augment=True), build(cfg, 'val')
    if val_max and len(val_db) > val_max:
        val_db = Subset(val_db, np.linspace(0, len(val_db) - 1, val_max).round().astype(int).tolist())
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_db, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True, drop_last=True,
                              num_workers=workers, pin_memory=True, generator=g)
    val_loader = DataLoader(val_db, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=False, drop_last=True,
                            num_workers=workers, pin_memory=True)
    return train_loader, val_loader


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--name', required=True, help='run name -> outputs/runs/<name>')
    ap.add_argument('--gpu', type=int, help='GPU number as shown by nvidia-smi; required unless CUDA_VISIBLE_DEVICES is set')
    ap.add_argument('--max_steps', type=int, help='default: TRAIN.MAX_STEPS of the config')
    ap.add_argument('--val_every', type=int, help='default: TRAIN.VAL_EVERY of the config')
    ap.add_argument('--val_max', type=int, default=0, help='cap on validation samples (windows or frames); 0 = all')
    ap.add_argument('--log_every', type=int, default=20)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init_weights', help='start from a train_badminton.py checkpoint (e.g. outputs/runs/baseline_v3/best.pth) '
                    'instead of the official weights alone; tensors it lacks, such as the attention layer, keep their initial values')
    ap.add_argument('--out_root', default=os.path.join(REPO, 'outputs', 'runs'))
    ap.add_argument('opts', nargs='*', help='config overrides, e.g. MODEL.TEMPORAL.SEQ_LEN 10 TRAIN.LR 2e-5')
    args = ap.parse_args()

    cfg = update_cfg(args.cfg)
    cfg.merge_from_list(args.opts)
    if args.max_steps is None:
        args.max_steps = cfg.TRAIN.MAX_STEPS
    if args.val_every is None:
        args.val_every = cfg.TRAIN.VAL_EVERY
    if cfg.DEVICE == 'cuda':
        print(f'GPU {select_gpu(args.gpu)}', flush=True)
    if cfg.TRAIN.VIEW_DROPOUT.PROB > 0:
        assert cfg.MODEL.TEMPORAL.ENABLE, 'TRAIN.VIEW_DROPOUT needs HeatFormerTemporal (MODEL.TEMPORAL.ENABLE: True)'
    if cfg.LOSS.SMOOTH > 0 and not use_sequences(cfg):
        print('note: LOSS.SMOOTH is ignored for single-frame batches (needs MODEL.TEMPORAL.SEQ_LEN >= 3)', flush=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)   # view dropout
    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'config.yaml'), 'w') as f:
        f.write(cfg.dump())
    with open(os.path.join(out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    model = build_heatformer(cfg)
    if args.init_weights:
        state = torch.load(args.init_weights, map_location='cpu')
        state = state.get('model', state)
        res = model.load_state_dict(state, strict=False)
        assert not res.unexpected_keys, f'unexpected keys in {args.init_weights}: {res.unexpected_keys[:10]}'
        print(f'init: loaded {len(state)} tensors from {args.init_weights}', flush=True)
    set_train_mode(model)
    named = trainable_parameters(model)
    params = [p for _, p in named]
    print(f'model {type(model).__name__}  attention {cfg.MODEL.TEMPORAL.ENABLE and cfg.MODEL.TEMPORAL.ATTENTION}  '
          f'align {cfg.MODEL.TEMPORAL.ALIGN if cfg.MODEL.TEMPORAL.ENABLE else "gt"}  trainable {sum(p.numel() for p in params):,} / '
          f'{sum(p.numel() for p in model.parameters()):,} parameters  frozen: {frozen_modules(model)}', flush=True)
    mult = cfg.TRAIN.TEMPORAL_LR_MULT
    groups = [{'params': [p for n, p in named if not n.startswith('temporal.')], 'lr': cfg.TRAIN.LR},
              {'params': [p for n, p in named if n.startswith('temporal.')], 'lr': cfg.TRAIN.LR * mult}]
    groups = [g for g in groups if g['params']]
    if mult != 1.0:
        print(f'temporal attention lr x{mult}: {sum(p.numel() for p in groups[-1]["params"]):,} parameters', flush=True)
    optimizer = torch.optim.Adam(groups, lr=cfg.TRAIN.LR, weight_decay=cfg.TRAIN.WD)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(cfg.TRAIN.LR_STEPS),
                                                     gamma=cfg.TRAIN.LR_FACTOR)

    train_loader, val_loader = build_loaders(cfg, args.val_max, args.workers, args.seed)
    unit = 'windows' if use_sequences(cfg) else 'frames'
    print(f'train {len(train_loader.dataset)} {unit}, val {len(val_loader.dataset)} {unit}, '
          f'batch {cfg.TRAIN.BATCH_SIZE}, T={cfg.MODEL.TEMPORAL.SEQ_LEN if use_sequences(cfg) else 1}, '
          f'{args.max_steps} steps, lr {cfg.TRAIN.LR} x{cfg.TRAIN.LR_FACTOR} at {list(cfg.TRAIN.LR_STEPS)}', flush=True)

    log_f = open(os.path.join(out_dir, 'log.csv'), 'a', newline='')
    log = csv.writer(log_f)
    keep = {n for n, _ in named}
    best = float('inf')

    def save(step, metrics):
        nonlocal best
        state = {'model': {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep},
                 'step': step, 'val': metrics, 'cfg': cfg.dump()}
        torch.save(state, os.path.join(out_dir, 'last.pth'))
        if metrics['pa_mpjpe_mm'] < best:
            best = metrics['pa_mpjpe_mm']
            torch.save(state, os.path.join(out_dir, 'best.pth'))

    def run_val(step):
        t0 = time.time()
        m = validate(model, cfg, val_loader)
        print(f'[val step {step}] ' + '  '.join(f'{k} {v:.2f}' for k, v in m.items() if k != 'bodies')
              + f'  ({m["bodies"]} bodies, {time.time() - t0:.0f}s)', flush=True)
        log.writerow(['val', step] + [f'{k}={v:.4f}' for k, v in m.items()])
        log_f.flush()
        save(step, m)

    run_val(0)
    step, running, t0 = 0, {}, time.time()
    while step < args.max_steps:
        for target in train_loader:
            preds_all, target, T = forward(model, cfg, target, rng)
            loss, parts = compute_loss(model, cfg, preds_all, target, T)
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss at step {step + 1}: {parts}')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + v
            if step % args.log_every == 0 or step == args.max_steps:
                n = args.log_every if step % args.log_every == 0 else step % args.log_every
                avg = {k: v / n for k, v in running.items()}
                running = {}
                el = time.time() - t0
                print(f'step {step}/{args.max_steps}  lr {scheduler.get_last_lr()[0]:.1e}  loss {sum(avg.values()):.4f}  '
                      + ' '.join(f'{k} {v:.4f}' for k, v in avg.items())
                      + f'  | {el / step:.2f} s/step, {(args.max_steps - step) * el / step / 60:.0f} min left'
                      + (f', peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB' if cfg.DEVICE == 'cuda' else ''),
                      flush=True)
                log.writerow(['train', step, f'{sum(avg.values()):.5f}'] + [f'{k}={v:.5f}' for k, v in avg.items()])
                log_f.flush()
            if step % args.val_every == 0 or step == args.max_steps:
                run_val(step)
            if step >= args.max_steps:
                break
    log_f.close()
    print(f'done. best PA-MPJPE {best:.2f} mm; checkpoints in {out_dir}', flush=True)


if __name__ == '__main__':
    main()
