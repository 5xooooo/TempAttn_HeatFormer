"""
Sequence inference: run HeatFormer + temporal attention over whole rallies and save the predictions.

    python tools/infer_sequence.py --cfg asset/train_badminton_temporal.yaml \
        --split test --max_rallies 2 --out outputs/infer

Each rally is cut into windows of SEQ_LEN frames (step WINDOW_STRIDE, plus one window aligned to
the end). A frame that falls into several windows keeps the prediction of the window in which it
is closest to the centre. One file per rally and player:
    <out>/<match>/<rally>_<player>.npz
        frame_indices (N,)   view_ids (V,)
        pose_rot6d (N,V,144)  pose_rotmat (N,V,24,3,3)  betas (N,V,10)  cam (N,V,3)
        joints (N,V,17,3)  verts (N,V,6890,3)   SMPL output in each camera frame, without translation
        transl (N,V,3)       add it to joints / verts to place them in the camera frame
        gt_joints (N,V,17,3) target['c_3d']
        mpjpe_mm, pa_mpjpe_mm (N,V)   root-relative errors of the final iteration
Paths come from the config or from environment variables (see the yaml).
"""
import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('HEATFORMER_ROOT_DIR', REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lib.core.config import update_cfg  # noqa: E402
from lib.dataset.badminton_sequence import build_badminton_sequence_dataset  # noqa: E402
from lib.models.build import build_heatformer  # noqa: E402
from lib.utils.eval_utils import batch_compute_similarity_transform_torch  # noqa: E402
from lib.utils.temporal_utils import fold_time, unfold_time  # noqa: E402
from lib.utils.utils import move_dict_to_device  # noqa: E402

SAVE_KEYS = {'pose': 'pose_rot6d', 'pose_mat': 'pose_rotmat', 'betas': 'betas', 'cam': 'cam',
             'regress_joints': 'joints', 'verts': 'verts', 'transl': 'transl'}


@torch.no_grad()
def infer_dataset(model, dataset, device, log=print):
    """Run every window of a BadmintonSequenceDataset; returns {(match, rally, player): result dict}."""
    model.eval()
    T = dataset.seq_len
    centre = (T - 1) / 2
    results, best_dist = {}, {}
    for wi in range(len(dataset)):
        target = dataset[wi]
        meta = target.pop('meta')
        key = (meta['match'], meta['rally'], meta['player'])
        target = {k: ({kk: vv[None] for kk, vv in v.items()} if isinstance(v, dict) else v[None])
                  for k, v in target.items()}                                   # add the batch axis
        move_dict_to_device(target, device)
        target, _ = fold_time(target)                                           # (T, V, ...)
        V = target['inp'].shape[1]
        preds = model(target, seq_len=T)[-1]

        out = {name: unfold_time(preds[k], T, n_view=V)[0].float().cpu().numpy() for k, name in SAVE_KEYS.items()}
        out['gt_joints'] = target['c_3d'].cpu().numpy()
        pj = preds['regress_joints'] - preds['regress_joints'][:, :1]
        gj = target['c_3d'].reshape(-1, 17, 3)
        gj = gj - gj[:, :1]
        out['mpjpe_mm'] = ((pj - gj).norm(dim=-1).mean(-1) * 1000).reshape(T, V).cpu().numpy()
        pa = batch_compute_similarity_transform_torch(pj, gj)
        out['pa_mpjpe_mm'] = ((pa - gj).norm(dim=-1).mean(-1) * 1000).reshape(T, V).cpu().numpy()

        res = results.setdefault(key, {})
        for t, frame in enumerate(meta['frame_indices'].tolist()):
            dist = abs(t - centre)
            if dist < best_dist.get((key, frame), float('inf')):
                best_dist[(key, frame)] = dist
                res[frame] = {k: v[t] for k, v in out.items()}
        log(f'  window {wi + 1}/{len(dataset)}  {key[0]}/{key[1]}_{key[2]}  '
            f'frames {meta["frame_indices"][0].item()}-{meta["frame_indices"][-1].item()}')

    final = {}
    for key, res in results.items():
        frames = sorted(res)
        final[key] = {k: np.stack([res[f][k] for f in frames]) for k in res[frames[0]]}
        final[key]['frame_indices'] = np.asarray(frames, np.int64)
        final[key]['view_ids'] = np.asarray(dataset.frame_dataset.use_views, np.int64)
    return final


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
    """First max_rallies 'match/rally' of the split that are long enough for one window."""
    ds = build_badminton_sequence_dataset(cfg, split)
    files = ds.frame_dataset.files
    names = []
    for fi, _ in ds.windows:
        name = f'{files[fi]["match"]}/{files[fi]["rally"]}'
        if name not in names:
            names.append(name)
        if len(names) == max_rallies:
            break
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=os.path.join(REPO, 'asset', 'train_badminton_temporal.yaml'))
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--rallies', nargs='*', help="'match/rally' names; default: the first --max_rallies of the split")
    ap.add_argument('--max_rallies', type=int, default=2)
    ap.add_argument('--weights', help='state dict (or {"model": state dict}) loaded on top of the base '
                                      'checkpoint, e.g. trained temporal / decoder weights')
    ap.add_argument('--out', default=os.path.join(REPO, 'outputs', 'infer'))
    ap.add_argument('opts', nargs='*', help='config overrides, e.g. MODEL.TEMPORAL.ALIGN pgt')
    args = ap.parse_args()

    cfg = update_cfg(args.cfg)
    cfg.merge_from_list(args.opts)
    assert cfg.MODEL.TEMPORAL.ENABLE, 'this script is for MODEL.TEMPORAL.ENABLE: True'

    model = build_heatformer(cfg)
    if args.weights:
        state = torch.load(args.weights, map_location='cpu')
        state = state.get('model', state)
        unexpected = model.load_state_dict(state, strict=False).unexpected_keys
        assert not unexpected, f'unexpected keys in {args.weights}: {unexpected[:10]}'
        print(f'Loaded {len(state)} tensors from {args.weights}')

    rallies = args.rallies or pick_rallies(cfg, args.split, args.max_rallies)
    print(f'rallies: {rallies}')
    dataset = build_badminton_sequence_dataset(cfg, args.split, rallies=rallies, cover_tail=True)
    assert len(dataset) > 0, 'no window: rallies missing from this split or shorter than SEQ_LEN'
    if cfg.DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    final = infer_dataset(model, dataset, cfg.DEVICE)
    print(f'{(time.time() - t0) / len(dataset):.2f} s per window of {dataset.seq_len} frames'
          + (f', peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB' if cfg.DEVICE == 'cuda' else ''))
    save_results(final, args.out)


if __name__ == '__main__':
    main()
