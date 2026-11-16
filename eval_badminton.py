"""
Evaluate infer_badminton.py outputs of several models against a reference, on the same frames.

    python eval_badminton.py --ref 1103 --out <dir> \
        --pred baseline_v3=<infer dir> temporal_v3=<infer dir> ... \
        --smooth baseline_v3:1.0          # optional: Gaussian-smoothed copy of a model (sigma in samples)

Every model is scored on the frames that all models have (temporal models skip rallies shorter than
SEQ_LEN, the per-frame baseline does not) and in the cameras that all models use (a 5-view model is
scored in the 3 cameras of the 3-view models). Metrics, per frame and averaged over cameras:
    MPJPE, PA-MPJPE (mm)         root-relative, as in infer_badminton.py
    Accel (mm/s^2)               mean root-relative joint acceleration of the prediction (jitter)
    Accel Error (mm/s^2)         mean |acceleration of prediction - acceleration of reference|
Accelerations use consecutive saved frames only (see lib/eval/metrics.py). The hard subset is the
top --hard_frac of frames by reference motion (lib/eval/hard_frames.py).

Writes to --out:
    summary.csv, summary.md   one row per model and subset (all / hard), plus the reference's Accel
    per_frame.npz             per-frame values of every model, frame ids and the hard mask
    args.json
"""
import argparse
import csv
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from lib.eval import metrics as M  # noqa: E402
from lib.eval.hard_frames import hard_mask, hard_threshold, motion_score  # noqa: E402
from lib.eval.reference import load_reference  # noqa: E402
from lib.eval.smoothing import gaussian_smooth  # noqa: E402

FIELDS = ('frame_indices', 'view_ids', 'joints', 'gt_joints')
METRICS = ('mpjpe', 'pa_mpjpe', 'accel', 'accel_err')
HEADERS = {'mpjpe': 'MPJPE (mm)', 'pa_mpjpe': 'PA-MPJPE (mm)', 'accel': 'Accel (mm/s²)',
           'accel_err': 'Accel Error (mm/s²)'}


def load_predictions(directory):
    """{(match, rally, player): {field: array}} for every <match>/<rally>_<player>.npz."""
    out = {}
    for path in sorted(glob.glob(os.path.join(directory, '*', '*.npz'))):
        match = os.path.basename(os.path.dirname(path))
        rally, player = os.path.basename(path)[:-4].rsplit('_', 1)
        with np.load(path) as z:
            out[(match, rally, int(player))] = {k: z[k] for k in FIELDS}
    if not out:
        raise SystemExit(f'no prediction files in {directory}')
    return out


def common_frames(preds, key):
    """Frame numbers of `key` present in every model."""
    frames = None
    for p in preds.values():
        f = p[key]['frame_indices']
        frames = f if frames is None else np.intersect1d(frames, f)
    return frames


def select(p, frames):
    """Rows of p (one model, one key) at the given frame numbers."""
    idx = np.searchsorted(p['frame_indices'], frames)
    assert np.array_equal(p['frame_indices'][idx], frames)
    return {k: (v if k == 'view_ids' else v[idx]) for k, v in p.items()}


def common_views(sel):
    """Camera ids used by every model, in the order of the first model (e.g. 3-view [0, 4, 9] vs
    5-view [0, 2, 4, 7, 9] -> [0, 4, 9])."""
    first, *rest = (list(s['view_ids']) for s in sel.values())
    return [v for v in first if all(v in r for r in rest)]


def pick_views(p, views):
    """Restrict one model's arrays (time first, then view) to the given camera ids."""
    idx = [list(p['view_ids']).index(v) for v in views]
    return {k: (np.asarray(views) if k == 'view_ids' else v if v.ndim < 2 else v[:, idx]) for k, v in p.items()}


def score_key(joints, ref, frames, step):
    """Per-frame metrics of one model on one rally and player, averaged over cameras."""
    return {'mpjpe': M.mpjpe(joints, ref).mean(1),
            'pa_mpjpe': M.pa_mpjpe(joints, ref).mean(1),
            'accel': M.nanmean(M.accel(joints, frames, step), axis=1),
            'accel_err': M.nanmean(M.accel_error(joints, ref, frames, step), axis=1)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred', nargs='+', required=True, metavar='NAME=DIR',
                    help='model name and its infer_badminton.py output directory')
    ap.add_argument('--ref', default='1103', help="reference source: '1103' (1103_smpl, the MAMMA reconstruction)")
    ap.add_argument('--smooth', nargs='*', default=[], metavar='NAME:SIGMA',
                    help='add a Gaussian-smoothed copy of model NAME (sigma in samples; repeat for a sweep)')
    ap.add_argument('--hard_frac', type=float, default=0.1, help='fraction of frames in the hard subset')
    ap.add_argument('--fps', type=float, default=M.FPS)
    ap.add_argument('--out', required=True)
    return ap.parse_args(argv)


def evaluate(preds, ref_source='1103', smooth=(), hard_frac=0.1, fps=M.FPS, log=print):
    """preds: {model: {key: fields}}. Returns (per_frame dict of arrays, summary rows)."""
    names = list(preds)
    keys = sorted(set.intersection(*(set(p) for p in preds.values())))
    for n, p in preds.items():
        dropped = len(p) - len(keys)
        if dropped:
            log(f'{n}: {dropped} rally/player files not in every model, left out')

    # Smoothed copies are made on each model's full sequence, before restricting to common frames.
    for spec in smooth:
        base, sigma = spec.rsplit(':', 1)
        sigma = float(sigma)
        name = f'{base}+gauss{sigma:g}'
        preds[name] = {k: dict(v, joints=gaussian_smooth(v['joints'], v['frame_indices'], sigma))
                       for k, v in preds[base].items()}
        names.append(name)

    rows = {n: {m: [] for m in METRICS} for n in names}
    info = {'match': [], 'rally': [], 'player': [], 'frame': [], 'score': [], 'ref_accel': []}
    step = None
    reduced = 0
    for key in keys:
        frames = common_frames({n: preds[n] for n in names}, key)
        if len(frames) == 0:
            continue
        sel = {n: select(preds[n][key], frames) for n in names}
        # Scores are per camera frame, so every model is scored on the cameras all of them use
        # (a 5-view model is compared with 3-view models in those 3 cameras only).
        views = common_views(sel)
        if not views:
            log(f'{key}: no camera shared by every model, left out')
            continue
        if any(len(s['view_ids']) != len(views) for s in sel.values()):
            reduced += 1
            sel = {n: pick_views(s, views) for n, s in sel.items()}
        step = step or M.frame_step(frames)
        ref, valid = load_reference(ref_source, sel[names[0]], key)
        frames, ref = frames[valid], ref[valid]
        for n in names:
            for m, v in score_key(sel[n]['joints'][valid], ref, frames, step).items():
                rows[n][m].append(v)
        info['ref_accel'].append(M.nanmean(M.accel(ref, frames, step), axis=1))
        info['score'].append(motion_score(ref, frames, step))
        info['frame'].append(frames)
        for k, v in zip(('match', 'rally', 'player'), key):
            info[k].append(np.full(len(frames), v))

    if reduced:
        log(f'{reduced} rally/player files scored on the cameras shared by every model only')
    per_frame = {k: np.concatenate(v) for k, v in info.items()}
    for n in names:
        for m in METRICS:
            per_frame[f'{n}/{m}'] = np.concatenate(rows[n][m])
    thr = hard_threshold(per_frame['score'], hard_frac)
    per_frame['hard'] = hard_mask(per_frame['score'], thr)
    log(f'{len(keys)} rally/player files, {len(per_frame["frame"])} frames, step {step} '
        f'({step / fps:.2f} s); hard: {per_frame["hard"].sum()} frames with reference motion >= {thr:.0f} mm/s²')

    summary = []
    subsets = {'all': np.ones(len(per_frame['frame']), bool), 'hard': per_frame['hard']}
    for subset, mask in subsets.items():
        for n in names:
            row = {'model': n, 'subset': subset, 'frames': int(mask.sum())}
            for m in METRICS:
                row[m] = float(M.nanmean(per_frame[f'{n}/{m}'][mask]))
            summary.append(row)
        summary.append({'model': f'reference ({ref_source})', 'subset': subset, 'frames': int(mask.sum()),
                        'mpjpe': np.nan, 'pa_mpjpe': np.nan, 'accel_err': np.nan,
                        'accel': float(M.nanmean(per_frame['ref_accel'][mask]))})
    return per_frame, summary


def markdown(summary):
    lines = ['| Model | Subset | Frames | ' + ' | '.join(HEADERS[m] for m in METRICS) + ' |',
             '|---|---|---:|' + '---:|' * len(METRICS)]
    for r in summary:
        vals = ['—' if np.isnan(r[m]) else f'{r[m]:.1f}' for m in METRICS]
        lines.append(f"| {r['model']} | {r['subset']} | {r['frames']} | " + ' | '.join(vals) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    args = parse_args(argv)
    preds = {}
    for spec in args.pred:
        name, directory = spec.split('=', 1)
        preds[name] = load_predictions(directory)
        print(f'{name}: {len(preds[name])} files from {directory}')
    per_frame, summary = evaluate(preds, args.ref, args.smooth, args.hard_frac, args.fps)

    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, 'per_frame.npz'), **per_frame)
    with open(os.path.join(args.out, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'subset', 'frames', *METRICS])
        w.writeheader()
        w.writerows(summary)
    table = markdown(summary)
    with open(os.path.join(args.out, 'summary.md'), 'w') as f:
        f.write(table + '\n')
    with open(os.path.join(args.out, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(table)
    print(f'written to {args.out}')


if __name__ == '__main__':
    main()
