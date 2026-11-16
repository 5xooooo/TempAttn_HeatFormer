"""
Cross-check an eval_badminton.py run against independent recomputations on the real outputs.

    python tools/check_eval.py --eval <eval dir> --pred baseline_v3=<infer dir> temporal_v3=<infer dir> ...

For every model and rally/player file in per_frame.npz:
  1. MPJPE and PA-MPJPE equal the mpjpe_mm / pa_mpjpe_mm that infer_badminton.py saved itself.
  2. Accel and Accel Error equal a plain frame-by-frame loop (no lib/eval code), which looks up the
     previous and next sample by frame number.
  3. The reference against itself gives Accel Error 0.
Prints the largest difference of each check and exits with status 1 if any is above --tol.
Slow on purpose (plain loops); --max_files limits the number of files per model.
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

FPS = 50


def loop_accel(x, frames, ref=None, step=5, fps=FPS):
    """(N, V, J, 3) -> (N,) mean over views of mean-joint |a| (or |a - a_ref|), root-relative, mm/s^2."""
    pos = {int(f): i for i, f in enumerate(frames)}
    dt = step / fps
    out = np.full(len(frames), np.nan)
    for i, f in enumerate(frames):
        a, b = pos.get(int(f) - step), pos.get(int(f) + step)
        if a is None or b is None:
            continue
        per_view = []
        for v in range(x.shape[1]):
            def acc(y):
                p = [y[k, v] - y[k, v, 0] for k in (a, i, b)]
                return (p[0] - 2 * p[1] + p[2]) / dt ** 2
            d = acc(x) if ref is None else acc(x) - acc(ref)
            per_view.append(np.mean([np.sqrt(np.sum(d[j] ** 2)) for j in range(d.shape[0])]) * 1000)
        out[i] = np.mean(per_view)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--pred', nargs='+', required=True, metavar='NAME=DIR')
    ap.add_argument('--max_files', type=int, default=0, help='files per model to check (0 = all)')
    ap.add_argument('--tol', type=float, default=1e-2, help='largest allowed difference (mm or mm/s^2)')
    args = ap.parse_args(argv)

    pf = np.load(os.path.join(args.eval, 'per_frame.npz'), allow_pickle=True)
    keys = sorted({(m, r, int(p)) for m, r, p in zip(pf['match'], pf['rally'], pf['player'])})
    if args.max_files:
        keys = keys[:args.max_files]
    worst = {}

    def record(name, diff):
        diff = np.nanmax(np.abs(diff)) if np.isfinite(diff).any() else 0.0
        worst[name] = max(worst.get(name, 0.0), float(diff))

    preds = dict(spec.split('=', 1) for spec in args.pred)

    def views_of(directory, match, rally, player):
        with np.load(os.path.join(directory, match, f'{rally}_{player}.npz')) as z:
            return list(z['view_ids'])

    for model, directory in preds.items():
        for match, rally, player in keys:
            sel = (pf['match'] == match) & (pf['rally'] == rally) & (pf['player'].astype(int) == player)
            frames = pf['frame'][sel]
            # cameras shared by every model, in the first model's order (as in eval_badminton.py)
            all_views = [views_of(d, match, rally, player) for d in preds.values()]
            shared = [v for v in all_views[0] if all(v in w for w in all_views[1:])]
            with np.load(os.path.join(directory, match, f'{rally}_{player}.npz')) as z:
                idx = np.searchsorted(z['frame_indices'], frames)
                assert np.array_equal(z['frame_indices'][idx], frames)
                cams = [list(z['view_ids']).index(v) for v in shared]
                joints, gt = z['joints'][idx][:, cams], z['gt_joints'][idx][:, cams]
                saved_mpjpe = z['mpjpe_mm'][idx][:, cams].mean(1)
                saved_pa = z['pa_mpjpe_mm'][idx][:, cams].mean(1)
            record(f'{model}: MPJPE vs infer mpjpe_mm', pf[f'{model}/mpjpe'][sel] - saved_mpjpe)
            record(f'{model}: PA-MPJPE vs infer pa_mpjpe_mm', pf[f'{model}/pa_mpjpe'][sel] - saved_pa)
            a_loop = loop_accel(joints, frames)
            assert np.array_equal(np.isnan(a_loop), np.isnan(pf[f'{model}/accel'][sel])), 'NaN pattern differs'
            record(f'{model}: Accel vs loop', pf[f'{model}/accel'][sel] - a_loop)
            record(f'{model}: Accel Error vs loop', pf[f'{model}/accel_err'][sel] - loop_accel(joints, frames, gt))
            record('reference: Accel vs loop', pf['ref_accel'][sel] - loop_accel(gt, frames))
            record('reference: Accel Error vs itself', loop_accel(gt, frames, gt))
        print(f'{model}: checked {len(keys)} files')

    failed = False
    for name, d in worst.items():
        ok = d <= args.tol
        failed |= not ok
        print(f'{"ok  " if ok else "FAIL"} {name}: max difference {d:.2e}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
