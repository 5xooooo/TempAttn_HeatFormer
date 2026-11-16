"""
Inference over whole rallies, saving per-frame predictions in one format for both models.

    python infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies 2 --out outputs/infer --gpu 0
    python infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --max_rallies 2 --out outputs/infer_baseline --gpu 0

--gpu takes the nvidia-smi number of one free GPU; without it CUDA_VISIBLE_DEVICES must be set.

MODEL.TEMPORAL.ENABLE True: each rally is cut into windows of SEQ_LEN frames (step WINDOW_STRIDE,
plus one window aligned to the end). A frame that falls into several windows keeps the prediction
of the window in which it is closest to the centre.
MODEL.TEMPORAL.ENABLE False: the original HeatFormer runs frame by frame (--batch frames at a time).
One file per rally and player:
    <out>/<match>/<rally>_<player>.npz
        frame_indices (N,)   view_ids (V,)
        pose_rot6d (N,V,144)  pose_rotmat (N,V,24,3,3)  betas (N,V,10)  cam (N,V,3)
        joints (N,V,17,3)  verts (N,V,6890,3)   SMPL output in each camera frame, without translation
        transl (N,V,3)       add it to joints / verts to place them in the camera frame
        gt_joints (N,V,17,3) target['c_3d']
        mpjpe_mm, pa_mpjpe_mm (N,V)   root-relative errors of the final iteration
Paths come from the config or from environment variables (see the yaml). Frames whose rally is
shorter than SEQ_LEN get no output in sequence mode; the baseline covers every frame.

--drop_view P: test with one camera missing. The camera at position P of each camera group
(e.g. P=1 with VIEW_GROUPS [[0,4,9],[1,5,8]] removes cameras 4 and 5) is left out of every frame
before the model, fuser included; view_ids and the per-view outputs then have V-1 entries.
Run P = 0 .. V-1 into separate --out directories to cover every missing camera.
"""
import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
os.environ.setdefault('HEATFORMER_ROOT_DIR', REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lib.core.config import update_cfg  # noqa: E402
from lib.utils.gpu import select_gpu  # noqa: E402
from lib.dataset.badminton import build_badminton_dataset  # noqa: E402
from lib.dataset.badminton_sequence import build_badminton_sequence_dataset, stack_time, use_sequences  # noqa: E402
from lib.models.build import build_heatformer  # noqa: E402
from lib.utils.eval_utils import batch_compute_similarity_transform_torch  # noqa: E402
from lib.utils.temporal_utils import fold_time, unfold_time  # noqa: E402
from lib.utils.utils import move_dict_to_device  # noqa: E402
from lib.utils.view_dropout import drop_position, select_views  # noqa: E402

SAVE_KEYS = {'pose': 'pose_rot6d', 'pose_mat': 'pose_rotmat', 'betas': 'betas', 'cam': 'cam',
             'regress_joints': 'joints', 'verts': 'verts', 'transl': 'transl'}


def frame_outputs(preds, target, T, V):
    """Saved fields of one forward: {name: array (T, V, ...)}. transl is computed here so the
    original model (which does not return it) and HeatFormerTemporal give the same fields."""
    out = {name: unfold_time(preds[k], T, n_view=V)[0].float().cpu().numpy()
           for k, name in SAVE_KEYS.items() if k in preds}
    gt = target['c_3d'].reshape(-1, 17, 3)
    if 'transl' not in out:
        out['transl'] = (gt[:, 0] - preds['regress_joints'][:, 0]).reshape(T, V, 3).cpu().numpy()
    out['gt_joints'] = target['c_3d'].cpu().numpy()
    pj = preds['regress_joints'] - preds['regress_joints'][:, :1]
    gj = gt - gt[:, :1]
    out['mpjpe_mm'] = ((pj - gj).norm(dim=-1).mean(-1) * 1000).reshape(T, V).cpu().numpy()
    pa = batch_compute_similarity_transform_torch(pj, gj)
    out['pa_mpjpe_mm'] = ((pa - gj).norm(dim=-1).mean(-1) * 1000).reshape(T, V).cpu().numpy()
    return out


def finalize(results, views):
    """views: {key: camera ids of that rally and player}."""
    final = {}
    for key, res in results.items():
        frames = sorted(res)
        final[key] = {k: np.stack([res[f][k] for f in frames]) for k in res[frames[0]]}
        final[key]['frame_indices'] = np.asarray(frames, np.int64)
        final[key]['view_ids'] = np.asarray(views[key], np.int64)
    return final


@torch.no_grad()
def infer_frames(model, dataset, device, batch=2, log=print, drop_view=None):
    """Original (per-frame) HeatFormer over a BadmintonDataset; returns {(match, rally, player): result dict}.
    The fuser cannot take a single frame, so an odd tail is run as a batch of 3.
    drop_view: position of a camera to leave out of every frame (None = all cameras)."""
    model.eval()
    starts = list(range(0, len(dataset), batch))
    if len(dataset) - starts[-1] == 1 and len(starts) > 1:
        starts.pop()
    bounds = list(zip(starts, starts[1:] + [len(dataset)]))
    results, views = {}, {}
    for bi, (a, b) in enumerate(bounds):
        rows = dataset.samples[a:b]
        target = stack_time([dataset.get(fi, k) for fi, k in rows])     # (n, V, ...)
        move_dict_to_device(target, device)
        keep = None if drop_view is None else drop_position(target['inp'].shape[1], drop_view)
        if keep is not None:
            target = select_views(target, keep)
        n, V = target['inp'].shape[:2]
        preds = model(target)[-1]
        out = frame_outputs(preds, target, n, V)
        for i, (fi, k) in enumerate(rows):
            meta = dataset.files[fi]
            key = (meta['match'], meta['rally'], int(meta['player']))
            views[key] = meta['use_views'] if keep is None else [meta['use_views'][i] for i in keep]
            results.setdefault(key, {})[int(meta['frames'][k])] = {kk: v[i] for kk, v in out.items()}
        log(f'  batch {bi + 1}/{len(bounds)}  {key[0]}/{key[1]}_{key[2]}  frame {int(meta["frames"][k])}')
    return finalize(results, views)


@torch.no_grad()
def infer_dataset(model, dataset, device, log=print, drop_view=None):
    """Run every window of a BadmintonSequenceDataset; returns {(match, rally, player): result dict}.
    drop_view: position of a camera to leave out of every frame (None = all cameras)."""
    model.eval()
    T = dataset.seq_len
    centre = (T - 1) / 2
    results, best_dist, views = {}, {}, {}
    for wi in range(len(dataset)):
        target = dataset[wi]
        meta = target.pop('meta')
        key = (meta['match'], meta['rally'], meta['player'])
        view_ids = meta['view_ids'].tolist()
        target = {k: ({kk: vv[None] for kk, vv in v.items()} if isinstance(v, dict) else v[None])
                  for k, v in target.items()}                                   # add the batch axis
        move_dict_to_device(target, device)
        target, _ = fold_time(target)                                           # (T, V, ...)
        if drop_view is not None:
            keep = drop_position(target['inp'].shape[1], drop_view)
            target = select_views(target, keep)
            view_ids = [view_ids[i] for i in keep]
        views[key] = view_ids
        V = target['inp'].shape[1]
        preds = model(target, seq_len=T)[-1]
        out = frame_outputs(preds, target, T, V)

        res = results.setdefault(key, {})
        for t, frame in enumerate(meta['frame_indices'].tolist()):
            dist = abs(t - centre)
            if dist < best_dist.get((key, frame), float('inf')):
                best_dist[(key, frame)] = dist
                res[frame] = {k: v[t] for k, v in out.items()}
        log(f'  window {wi + 1}/{len(dataset)}  {key[0]}/{key[1]}_{key[2]}  '
            f'frames {meta["frame_indices"][0].item()}-{meta["frame_indices"][-1].item()}')

    return finalize(results, views)


def check_result(res):
    """Problems found in one saved result (empty list = looks sane)."""
    problems = []
    for k, v in res.items():
        if not np.issubdtype(v.dtype, np.floating):
            continue
        if not np.isfinite(v).all():
            problems.append(f'{k}: non-finite values')
        elif len(v) > 1 and np.allclose(v, v[:1]):
            problems.append(f'{k}: identical in every frame')
    if np.abs(res['joints']).max() > 3:
        problems.append('joints: larger than 3 m from the body origin')
    if np.abs(res['betas']).max() > 10:
        problems.append('betas: |beta| > 10')
    return problems


def save_results(final, out_dir, log=print):
    paths = []
    for (match, rally, player), res in final.items():
        path = os.path.join(out_dir, match, f'{rally}_{player}.npz')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, match=match, rally=rally, player=player, **res)
        problems = check_result(res)
        log(f'saved {path}: {len(res["frame_indices"])} frames x {len(res["view_ids"])} views, '
            f'MPJPE {res["mpjpe_mm"].mean():.1f} mm, PA-MPJPE {res["pa_mpjpe_mm"].mean():.1f} mm'
            + (f'  !! {problems}' if problems else '  (fields finite and varying)'))
        paths.append(path)
    return paths


def pick_rallies(cfg, split, max_rallies):
    """First max_rallies 'match/rally' of the split (in sequence mode: those long enough for one window)."""
    if use_sequences(cfg):
        ds = build_badminton_sequence_dataset(cfg, split)
        files, order = ds.frame_dataset.files, [fi for fi, _ in ds.windows]
    else:
        ds = build_badminton_dataset(cfg, split)
        files, order = ds.files, [fi for fi, _ in ds.samples]
    names = []
    for fi in order:
        name = f'{files[fi]["match"]}/{files[fi]["rally"]}'
        if name not in names:
            names.append(name)
        if len(names) == max_rallies:
            break
    return names


def load_weights(model, path):
    """Load a (possibly partial) state dict, e.g. train_badminton.py's last.pth, on top of the base checkpoint."""
    state = torch.load(path, map_location='cpu')
    # 'model': train_badminton.py; 'trainable': checkpoints of the earlier badminton fine-tune
    state = state.get('model', state.get('trainable', state))
    unexpected = model.load_state_dict(state, strict=False).unexpected_keys
    assert not unexpected, f'unexpected keys in {path}: {unexpected[:10]}'
    return len(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=os.path.join(REPO, 'configs', 'badminton_temporal.yaml'))
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--gpu', type=int, help='GPU number as shown by nvidia-smi; required unless CUDA_VISIBLE_DEVICES is set')
    ap.add_argument('--rallies', nargs='*', help="'match/rally' names; default: the first --max_rallies of the split")
    ap.add_argument('--max_rallies', type=int, default=2)
    ap.add_argument('--weights', help='state dict (or {"model": state dict}) loaded on top of the base '
                                      'checkpoint, e.g. trained temporal / decoder weights')
    ap.add_argument('--out', default=os.path.join(REPO, 'outputs', 'infer'))
    ap.add_argument('--batch', type=int, default=2, help='frames per forward for the per-frame baseline')
    ap.add_argument('--drop_view', type=int, help='test with one camera missing: its position in the camera group '
                                                  '(0 .. NUM_VIEWS-1), removed from every frame')
    ap.add_argument('opts', nargs='*', help='config overrides, e.g. MODEL.TEMPORAL.SEQ_LEN 16')
    args = ap.parse_args()

    cfg = update_cfg(args.cfg)
    cfg.merge_from_list(args.opts)
    if cfg.DEVICE == 'cuda':
        print(f'GPU {select_gpu(args.gpu)}', flush=True)
    model = build_heatformer(cfg)
    if args.weights:
        print(f'Loaded {load_weights(model, args.weights)} tensors from {args.weights}')

    rallies = args.rallies or pick_rallies(cfg, args.split, args.max_rallies)
    print(f'rallies: {rallies}')
    if args.drop_view is not None:
        assert cfg.MODEL.TEMPORAL.ENABLE, '--drop_view needs HeatFormerTemporal (MODEL.TEMPORAL.ENABLE: True)'
        print(f'camera at position {args.drop_view} of each group left out', flush=True)
    if cfg.DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if use_sequences(cfg):
        dataset = build_badminton_sequence_dataset(cfg, args.split, rallies=rallies, cover_tail=True)
        assert len(dataset) > 0, 'no window: rallies missing from this split or shorter than SEQ_LEN'
        final = infer_dataset(model, dataset, cfg.DEVICE, drop_view=args.drop_view)
        unit = f'window of {dataset.seq_len} frames'
    else:
        dataset = build_badminton_dataset(cfg, args.split, rallies=rallies)
        assert len(dataset) > 1, 'need at least 2 frames'
        final = infer_frames(model, dataset, cfg.DEVICE, batch=args.batch, drop_view=args.drop_view)
        unit = f'batch of {args.batch} frames'
    if cfg.DEVICE == 'cuda':
        torch.cuda.synchronize()
        mem = f', peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB'
    else:
        mem = ''
    print(f'{(time.time() - t0) / max(1, len(dataset)):.2f} s per {unit}{mem}')
    save_results(final, args.out)


if __name__ == '__main__':
    main()
