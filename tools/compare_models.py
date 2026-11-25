"""
Paired comparison of models from an eval_badminton.py run: is A better than B on every rally, or on average only?

    python tools/compare_models.py --eval <eval dir> --pair temporal_v3:control_v3 control_v3:control_v5

For each pair A:B the per-frame difference A - B (negative: A is better) is averaged within every rally/player
file, then reported as: mean over frames, mean over files, 95 % bootstrap interval over files, and the share of
files where A is better. All frames and hard frames; MPJPE, PA-MPJPE (mm) and Accel Error (mm/s^2).
The interval covers the sampling of test files only, not the randomness of training.
"""
import argparse
import os

import numpy as np

METRICS = ('mpjpe', 'pa_mpjpe', 'accel_err')


def paired(diff, files, mask, n_boot=5000, seed=0):
    """diff: (N,) per-frame A - B (NaN = undefined), files: (N,) integer file ids, mask: (N,) frames to use.
    Returns dict with frame mean, file mean, interval [lo, hi], share of files with A better, file count."""
    ok = mask & np.isfinite(diff)
    if not ok.any():
        raise ValueError('no frame with a defined difference')
    n = np.bincount(files[ok])
    total = np.bincount(files[ok], diff[ok])
    per_file = total[n > 0] / n[n > 0]
    rng = np.random.default_rng(seed)
    boot = per_file[rng.integers(0, len(per_file), (n_boot, len(per_file)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'frames': float(diff[ok].mean()), 'files': float(per_file.mean()), 'lo': float(lo), 'hi': float(hi),
            'better': float(np.mean(per_file < 0)), 'n_files': len(per_file)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval', required=True, help='eval_badminton.py output directory')
    ap.add_argument('--pair', nargs='+', required=True, metavar='A:B')
    args = ap.parse_args(argv)
    with np.load(os.path.join(args.eval, 'per_frame.npz'), allow_pickle=True) as z:
        pf = {k: z[k] for k in z.files}
    keys = np.array([f'{m}/{r}/{p}' for m, r, p in zip(pf['match'], pf['rally'], pf['player'])])
    _, files = np.unique(keys, return_inverse=True)
    print('| Frames | Metric | A − B | Mean over frames | Mean over files [95 %] | A better (files) |')
    print('|---|---|---|---:|---:|---:|')
    for subset, mask in (('all', np.ones(len(keys), bool)), ('hard', pf['hard'])):
        for metric in METRICS:
            for pair in args.pair:
                a, b = pair.split(':')
                for m in (a, b):
                    if f'{m}/{metric}' not in pf:
                        raise SystemExit(f'model {m!r} is not in {args.eval}/per_frame.npz')
                r = paired(pf[f'{a}/{metric}'] - pf[f'{b}/{metric}'], files, mask)
                print(f"| {subset} | {metric} | {a} − {b} | {r['frames']:+.2f} | {r['files']:+.2f} "
                      f"[{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['better'] * 100:.0f}% of {r['n_files']} |")


if __name__ == '__main__':
    main()
