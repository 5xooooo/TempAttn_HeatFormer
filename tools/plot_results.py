"""
Figures for the evaluation (static PNG, for slides and the report).

    # metric bars of every model, all frames and hard frames, from eval_badminton.py output
    python tools/plot_results.py summary --eval <eval dir> --out figures/metrics.png

    # one rally and player over time: per-frame MPJPE and a joint trajectory against the reference
    python tools/plot_results.py timeline --eval <eval dir> --pred baseline_v3=<dir> temporal_v3=<dir> \
        --key 250111_1/1_01_00_0 --out figures/timeline_1_01_00_0.png

    # validation MPJPE during training (log.csv and config.yaml of each training run)
    python tools/plot_results.py curves --runs <outputs/runs> --models baseline_v3 control_v5 control_v3 \\
        temporal_v3 smooth_v3 --zoom control_v5 control_v3 temporal_v3 smooth_v3 --out figures/val_curves.png

Colours follow the model, never its rank: each model name keeps the same colour in every figure
(MODEL_COLORS; unknown names take the next free slot of PALETTE).
"""
import argparse
import csv
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lib.eval.metrics import root_relative  # noqa: E402

# Categorical palette in fixed order (validated light-mode steps).
PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
REF_COLOR = '#52514e'          # reference: neutral ink, not a series colour
TEXT, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
# With more models than hues, a colour stands for a role, and a figure never shows two models with one colour:
# 5 cams: blue / purple; 3 cams without smoothness: orange / green; attention only: teal;
# smoothness only: red; attention + smoothness: yellow; its x10 attention learning rate: pink.
MODEL_COLORS = {'5view': PALETTE[0], 'baseline_v3': PALETTE[1], 'temporal_v3': PALETTE[2],
                'smooth_v3': PALETTE[3], 'smooth_drop_v3': PALETTE[4],
                'control_v3': PALETTE[5], 'control_v5': PALETTE[6], 'control_smooth_v3': PALETTE[7],
                'initb_smooth_v3': PALETTE[7], 'initb_temporal_smooth_v3': PALETTE[3],
                'initb_temporal_lr10_v3': PALETTE[4], 'initb_smooth20_v3': PALETTE[5]}
METRICS = [('mpjpe', 'MPJPE (mm)'), ('pa_mpjpe', 'PA-MPJPE (mm)'),
           ('accel', 'Accel (mm/s²)'), ('accel_err', 'Accel Error (mm/s²)')]
REF_LABELS = {'1103': 'MAMMA reconstruction (1103_smpl)'}
JOINT_NAMES = ['pelvis', 'r_hip', 'r_knee', 'r_ankle', 'l_hip', 'l_knee', 'l_ankle', 'spine', 'thorax',
               'neck', 'head', 'l_shoulder', 'l_elbow', 'l_wrist', 'r_shoulder', 'r_elbow', 'r_wrist']


def color_of(name, used):
    if name not in MODEL_COLORS:
        free = [c for c in PALETTE if c not in MODEL_COLORS.values() and c not in used.values()]
        MODEL_COLORS[name] = free[0] if free else MUTED
    used[name] = MODEL_COLORS[name]
    return MODEL_COLORS[name]


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def read_summary(eval_dir):
    with open(os.path.join(eval_dir, 'summary.csv')) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for m, _ in METRICS:
            r[m] = float(r[m]) if r[m] not in ('', 'nan') else np.nan
    return rows


def plot_summary(eval_dir, out, models=None, fig_title=None):
    rows = read_summary(eval_dir)
    available = [r['model'] for r in rows if r['subset'] == 'all' and not r['model'].startswith('reference')]
    missing = [m for m in models or [] if m not in available]
    if missing:
        raise SystemExit(f'not in {eval_dir}/summary.csv: {missing}')
    models = models or available
    ref_name = next(r['model'] for r in rows if r['model'].startswith('reference'))
    subsets = [('all', 'All frames'), ('hard', 'Hard frames')]
    used = {}
    fig, axes = plt.subplots(len(subsets), len(METRICS), figsize=(15, 1.2 + 0.55 * len(models) * len(subsets)),
                             sharey=True, squeeze=False)
    for si, (subset, subset_title) in enumerate(subsets):
        by = {r['model']: r for r in rows if r['subset'] == subset}
        for mi, (m, title) in enumerate(METRICS):
            ax = axes[si, mi]
            vals = [by[n][m] for n in models]
            y = np.arange(len(models))
            ax.barh(y, vals, height=0.6, color=[color_of(n, used) for n in models], edgecolor='white', linewidth=2)
            vmax = np.nanmax(vals + ([by[ref_name][m]] if m == 'accel' else []))
            for yi, v in zip(y, vals):
                ax.text(v + vmax * 0.01, yi, f'{v:.0f}' if v >= 100 else f'{v:.1f}', va='center',
                        fontsize=9, color=TEXT)
            if m == 'accel':                        # the reference's own motion: what the prediction should match
                ax.axvline(by[ref_name][m], color=REF_COLOR, linestyle='--', linewidth=1.5)
                ax.text(by[ref_name][m], 1.0, ' reference', color=MUTED, fontsize=8, va='bottom',
                        transform=ax.get_xaxis_transform())    # x in data, y at the top edge
            ax.set_xlim(0, vmax * 1.18)
            ax.set_yticks(y)
            ax.set_yticklabels(models, fontsize=10, color=TEXT)
            style(ax)
            if si == 0:
                ax.set_title(title, fontsize=11, color=TEXT, loc='left')
        n_frames = by[models[0]]['frames']
        axes[si, 0].set_ylabel(f'{subset_title}\n({n_frames} frames)', fontsize=10, color=TEXT)
    axes[0, 0].invert_yaxis()                       # shared y: invert once, first model on top
    ref = ref_name[len("reference ("):-1]
    ref = REF_LABELS.get(ref, ref)
    note = (f'MPJPE, PA-MPJPE, Accel Error: lower is better · Accel: closer to the reference '
            f'(dashed line) is better, lower means over-smoothed · reference: {ref}')
    fig.suptitle(f'{fig_title}\n{note}' if fig_title else note, x=0.01, ha='left', fontsize=10, color=MUTED)
    fig.tight_layout()
    save(fig, out)


def load_key(directory, key):
    match, rest = key.split('/')
    with np.load(os.path.join(directory, match, f'{rest}.npz')) as z:
        return {k: z[k] for k in ('frame_indices', 'joints', 'gt_joints', 'view_ids')}


def plot_timeline(eval_dir, preds, key, out, joint=16, view=0):
    """Top: per-frame MPJPE of each model, hard frames shaded. Bottom: height (camera y, root-relative)
    of one joint in one camera, models against the reference."""
    match, rest = key.split('/')
    rally, player = rest.rsplit('_', 1)
    pf = np.load(os.path.join(eval_dir, 'per_frame.npz'), allow_pickle=True)
    sel = (pf['match'] == match) & (pf['rally'] == rally) & (pf['player'].astype(int) == int(player))
    if not sel.any():
        raise SystemExit(f'{key} not in {eval_dir}/per_frame.npz')
    frames, hard = pf['frame'][sel], pf['hard'][sel]
    t = frames / 50.0
    used = {}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for ax in (ax1, ax2):
        for f in t[hard]:
            ax.axvspan(f - 0.05, f + 0.05, color='#f1f0ec', zorder=0, linewidth=0)
    for name in preds:
        ax1.plot(t, pf[f'{name}/mpjpe'][sel], color=color_of(name, used), linewidth=2, label=name)
    ax1.set_ylabel('MPJPE (mm)', color=TEXT)
    ax1.set_title(f'{key}  ·  shaded: hard frames', fontsize=11, color=TEXT, loc='left')

    # `view` is a position in the first model's cameras; every model is read in that same camera id
    cam = int(load_key(next(iter(preds.values())), key)['view_ids'][view])
    ref_drawn = False
    for name, directory in preds.items():
        d = load_key(directory, key)
        idx = np.searchsorted(d['frame_indices'], frames)
        v = list(d['view_ids']).index(cam)
        if not ref_drawn:
            ref = root_relative(d['gt_joints'][idx])[:, v, joint, 1] * -1000      # camera y points down
            ax2.plot(t, ref, color=REF_COLOR, linewidth=2, linestyle='--', label='reference')
            ref_drawn = True
        ax2.plot(t, root_relative(d['joints'][idx])[:, v, joint, 1] * -1000, color=color_of(name, used),
                 linewidth=2, label=name)
    ax2.set_ylabel(f'{JOINT_NAMES[joint]} height above pelvis\n(camera {cam}, mm)', color=TEXT)
    ax2.set_xlabel('time (s)', color=TEXT)
    for ax in (ax1, ax2):
        style(ax)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.legend(frameon=False, fontsize=9, ncol=len(preds) + 1, loc='upper right')
    fig.tight_layout()
    save(fig, out)


def read_val(run_dir, with_start=False):
    """(steps, validation MPJPE in mm) from a training run's log.csv; step 0 (before training) only if asked."""
    steps, vals = [], []
    with open(os.path.join(run_dir, 'log.csv')) as f:
        for line in f:
            p = line.strip().split(',')
            if p[0] == 'val' and (int(p[1]) > 0 or with_start):
                steps.append(int(p[1]))
                vals.append(float(dict(x.split('=') for x in p[2:])['mpjpe_mm']))
    return np.array(steps), np.array(vals)


def plot_curves(runs, models, zoom, out, fig_title=None, start_label=None):
    """Left: validation MPJPE of every model over training. Right: the models in `zoom`, second half of their
    training. Dotted lines: learning-rate drops (TRAIN.LR_STEPS of each run). Dashed: attention off.
    start_label: also draw the validation MPJPE at step 0 of the first model (runs that share an initialisation)."""
    import yaml
    fig, axes = plt.subplots(1, 2 if zoom else 1, figsize=(17 if zoom else 10.5, 6.4), squeeze=False,
                             gridspec_kw={'width_ratios': [1.5, 1]} if zoom else None)
    used, views, start = {}, set(), None
    if start_label:
        steps0, vals0 = read_val(os.path.join(runs, models[0]), with_start=True)
        start = vals0[0] if steps0[0] == 0 else None
    for ax, names in zip(axes[0], (models, zoom)):
        drops, ends = set(), []
        for name in names:
            steps, vals = read_val(os.path.join(runs, name))
            with open(os.path.join(runs, name, 'config.yaml')) as f:
                cfg = yaml.safe_load(f)
            drops.update(cfg['TRAIN']['LR_STEPS'])
            views.add(cfg['DATASET']['NUM_VIEWS'])
            keep = steps >= (steps[-1] / 2 if ax is not axes[0, 0] else 0)
            ax.plot(steps[keep] / 1000, vals[keep], color=color_of(name, used), linewidth=2.2, marker='o',
                    markersize=5, linestyle='-' if cfg['MODEL']['TEMPORAL']['ATTENTION'] else '--',
                    label=f"{name} ({cfg['DATASET']['NUM_VIEWS']} cams)")
            if ax is not axes[0, 0] or name not in zoom:        # final values, once per model
                ends.append((vals[-1], steps[-1] / 1000))
        gap, last = 0.035 * np.ptp(ax.get_ylim()), -np.inf
        for v, x in sorted(ends):                               # lift labels that would overlap
            last = max(v, last + gap)
            ax.annotate(f'{v:.1f}', (x, last), xytext=(7, 0), textcoords='offset points', va='center',
                        fontsize=10, color=TEXT)
        if start is not None:
            ax.axhline(start, color=MUTED, linestyle='-.', linewidth=1.4, zorder=0)
            ax.text(0.01, start, f' {start_label}: {start:.1f}', transform=ax.get_yaxis_transform(), va='bottom',
                    fontsize=10, color=MUTED)
        lo, hi = ax.get_xlim()
        for d in drops:
            ax.axvline(d / 1000, color=MUTED, linestyle=':', linewidth=1.4, zorder=0)
        ax.set_xlim(lo, hi + (hi - lo) * 0.04)
        style(ax)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_xlabel('training updates (×1000)', color=TEXT)
        ax.set_ylabel('validation MPJPE (mm)', color=TEXT)
    axes[0, 0].set_title('Full training', fontsize=11, color=TEXT, loc='left')
    axes[0, 0].legend(frameon=False, fontsize=10, loc='upper right')
    if zoom:
        axes[0, 1].set_title('Second half of training', fontsize=11, color=TEXT, loc='left')
    note = ['Lower is better', 'dotted: learning-rate drop', 'dashed: attention off']
    if 'baseline_v3' in models:
        note.append('baseline_v3 is validated on single frames, the others on 8-frame windows')
    if len(views) > 1:
        note.append('5-camera runs average 5 cameras, 3-camera runs 3')
    note = ' · '.join(note)
    fig.suptitle(f'{fig_title}\n{note}' if fig_title else note, x=0.01, ha='left', fontsize=10, color=MUTED)
    fig.tight_layout()
    save(fig, out)


def save(fig, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=200, facecolor='white')
    plt.close(fig)
    print(f'saved {out}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('summary')
    s.add_argument('--eval', required=True, help='eval_badminton.py output directory')
    s.add_argument('--models', nargs='+', help='models to show, in this order (default: all)')
    s.add_argument('--title', help='figure title')
    s.add_argument('--out', required=True)
    t = sub.add_parser('timeline')
    t.add_argument('--eval', required=True)
    t.add_argument('--pred', nargs='+', required=True, metavar='NAME=DIR')
    t.add_argument('--key', required=True, help='<match>/<rally>_<player>, e.g. 250111_1/1_01_00_0')
    t.add_argument('--joint', type=int, default=16, help='H36M joint index (16 = right wrist)')
    t.add_argument('--view', type=int, default=0, help='camera position within the group')
    t.add_argument('--out', required=True)
    c = sub.add_parser('curves')
    c.add_argument('--runs', required=True, help='directory with one folder per training run')
    c.add_argument('--models', nargs='+', required=True, help='run folder names')
    c.add_argument('--zoom', nargs='*', default=[], help='runs to repeat in a close-up of their second half')
    c.add_argument('--title', help='figure title')
    c.add_argument('--start', metavar='LABEL', help='draw the step-0 validation of the first run, labelled LABEL')
    c.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'curves':
        plot_curves(args.runs, args.models, args.zoom, args.out, args.title, args.start)
    elif args.cmd == 'summary':
        plot_summary(args.eval, args.out, args.models, args.title)
    else:
        preds = dict(p.split('=', 1) for p in args.pred)
        plot_timeline(args.eval, preds, args.key, args.out, args.joint, args.view)


if __name__ == '__main__':
    main()
