"""
Experiment dashboard for TempAttn_HeatFormer: pick experiments, compare their settings, validation curves and test
results in the browser. Reads the run directories (config.yaml, args.json, log.csv) and the eval_badminton.py outputs
(per_frame.npz) directly, so a rebuilt eval or a new log point shows up on the next page load.

    source env.sh
    python tools/exp_dashboard/server.py            # then open http://localhost:8765 (VS Code forwards the port)
    python tools/exp_dashboard/server.py --port 9000 --eval /path/to/eval_dir

What is read, and from where, is listed in tools/exp_dashboard/experiments.json: the experiments (group, run directory,
note), the eval directories, and glob patterns under which new eval directories are picked up. Eval directories whose
frame lists are identical are merged into one test set, so models evaluated in separate runs can be compared.
Paired differences use tools/compare_models.py (per-file means, 95 % bootstrap over files), the same numbers as the
Excel workbook. Nothing is written anywhere.
"""
import argparse
import glob
import json
import math
import os
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'tools'))
from compare_models import paired  # noqa: E402
sys.path.insert(0, HERE)
from labels import display_name, gauss_name  # noqa: E402

METRICS = ('mpjpe', 'pa_mpjpe', 'accel', 'accel_err')
CROP_FPS = 10            # crops_1103 keep every 5th frame of the 50 fps video
VIDEO_FPS = 50


def jsonable(x):
    """NaN/inf -> None, numpy -> python, recursively."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 5)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def flat(d, p=''):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f'{p}{k}.'))
        else:
            out[f'{p}{k}'] = v
    return out


# ------------------------------------------------------------------ experiments (run directories)
def read_log(path):
    """log.csv -> (val points [{step, mpjpe, pa_mpjpe, mpvpe, bodies}], last train step)."""
    val, last = [], 0
    if not os.path.exists(path):
        return val, last
    for line in open(path):
        p = line.strip().split(',')
        if len(p) < 2:
            continue
        if p[0] == 'val':
            kv = dict(x.split('=', 1) for x in p[2:] if '=' in x)
            val.append({'step': int(p[1]), 'mpjpe': float(kv.get('mpjpe_mm', 'nan')),
                        'pa_mpjpe': float(kv.get('pa_mpjpe_mm', 'nan')), 'mpvpe': float(kv.get('mpvpe_mm', 'nan')),
                        'bodies': int(float(kv['bodies'])) if 'bodies' in kv else None})
            last = max(last, int(p[1]))
        elif p[0] == 'train':
            last = max(last, int(p[1]))
    return val, last


def launcher_state(name, log_dirs):
    for d in log_dirs:
        f = os.path.join(d, f'{name}.log')
        if os.path.exists(f):
            txt = open(f, errors='replace').read()
            if 'Traceback' in txt:
                return 'error'
            if 'done. best' in txt:
                return 'done'
            return 'running'
    return None


def experiment_info(e, log_dirs):
    """Settings, validation log and training state of one experiment."""
    info = {k: e.get(k) for k in ('name', 'group', 'init', 'note')}
    d = e.get('run_dir')
    cfg, args = {}, {}
    if d and os.path.exists(os.path.join(d, 'config.yaml')):
        cfg = flat(yaml.safe_load(open(os.path.join(d, 'config.yaml'))))
    if d and os.path.exists(os.path.join(d, 'args.json')):
        args = json.load(open(os.path.join(d, 'args.json')))
    val, last = read_log(os.path.join(d, 'log.csv')) if d else ([], 0)
    max_steps = cfg.get('TRAIN.MAX_STEPS') or args.get('max_steps')
    T = int(cfg.get('MODEL.TEMPORAL.SEQ_LEN') or 1)
    seq = T > 1
    bs = int(cfg.get('TRAIN.BATCH_SIZE') or 1)
    fps_step = bs * T if seq else bs
    gap = cfg.get('MODEL.TEMPORAL.FRAME_GAP')
    gap_s = ((gap or 0) / VIDEO_FPS or 1 / CROP_FPS) if seq else None
    s = {
        '起點': e.get('init'),
        '鏡頭數': cfg.get('DATASET.NUM_VIEWS'),
        '每步幀數': fps_step if cfg else None,
        '幀間隔 (s)': round(gap_s, 3) if gap_s else ('隨機' if cfg else None),
        '視窗涵蓋 (s)': round((T - 1) * gap_s, 3) if gap_s else None,
        '視窗步距': cfg.get('MODEL.TEMPORAL.WINDOW_STRIDE') if seq else None,
        'attention': cfg.get('MODEL.TEMPORAL.ATTENTION'),
        'attention lr 倍數': cfg.get('TRAIN.TEMPORAL_LR_MULT') or 1.0 if cfg.get('MODEL.TEMPORAL.ATTENTION') else None,
        'smooth loss': cfg.get('LOSS.SMOOTH'),
        'view dropout': cfg.get('TRAIN.VIEW_DROPOUT.PROB'),
        '總步數': max_steps,
        '降學習率': str(cfg.get('TRAIN.LR_STEPS')) if cfg.get('TRAIN.LR_STEPS') is not None else None,
        '學習率': cfg.get('TRAIN.LR'),
        'seed': args.get('seed'),
        '看過的幀數': fps_step * max_steps if cfg and max_steps else None,
    }
    s.update(e.get('settings') or {})
    if s.get('每步幀數') and s.get('總步數') and not s.get('看過的幀數'):
        s['看過的幀數'] = s['每步幀數'] * s['總步數']
    if e.get('init') == 'baseline_v3' and s.get('看過的幀數'):
        s['看過的幀數'] += 80000
    info['label'] = display_name(e.get('init'), s.get('鏡頭數'), T if seq else None, s.get('幀間隔 (s)'), s.get('attention'),
                                 s.get('attention lr 倍數'), s.get('smooth loss'), s.get('view dropout'), s.get('總步數'),
                                 s.get('每步幀數'), s.get('seed')) if s.get('attention') is not None else e['name']
    if e.get('label'):
        info['label'] = e['label']
    state = launcher_state(e['name'], log_dirs)
    if not d:
        state = 'post'
    elif state is None:
        state = 'done' if os.path.exists(os.path.join(d, 'last.pth')) and (not max_steps or last >= max_steps) else (
            'running' if val else 'missing')
    vg = None
    if val and val[-1]['bodies']:
        b = val[-1]['bodies']
        vg = f"T{T}｜{s['幀間隔 (s)']} s｜{b:,}" if seq else f'單幀｜{b:,}'
    info.update({'settings': s, 'config': {k: v for k, v in cfg.items() if not isinstance(v, (list, dict)) or len(str(v)) < 80},
                 'val': val, 'step': last, 'max_steps': max_steps, 'state': state, 'val_group': vg,
                 'frames_per_step': s.get('每步幀數'), 'lr_steps': cfg.get('TRAIN.LR_STEPS') or []})
    return info


def chain_parents(entries, exps):
    """An entry with "parent" continued that run from its last.pth: put the parent's log in front, shift this
    run's steps by the parent's total, and sum steps and frames, so curves and settings show the whole training."""
    by = {x['name']: x for x in exps}
    done = set()

    def fix(e, x):
        p = by.get(e.get('parent'))
        if not p or x['name'] in done:
            return
        pe = next((y for y in entries if y['name'] == p['name']), {})
        fix(pe, p)                                    # a parent may itself be an extension
        done.add(x['name'])
        off = p.get('max_steps') or p.get('step') or 0
        own = [v for v in x['val'] if v['step'] > 0]
        x['val'] = [dict(v) for v in p['val']] + [dict(v, step=v['step'] + off) for v in own]
        x['step'] = off + x['step'] if x['step'] else off
        x['max_steps'] = off + (x['max_steps'] or 0)
        x['lr_steps'] = list(p.get('lr_steps') or []) + [off + s for s in (x.get('lr_steps') or [])]
        x['stages'] = list(p.get('stages') or []) + [off]
        s, ps = x['settings'], p['settings']
        for k in ('總步數', '看過的幀數'):
            if s.get(k) is not None and ps.get(k) is not None:
                s[k] = ps[k] + s[k]
        if s.get('降學習率') is not None:
            s['降學習率'] = str(x['lr_steps'])
        if ps.get('seed') is not None and s.get('seed') is not None and ps['seed'] != s['seed']:
            s['seed'] = f"{ps['seed']} → {s['seed']}"
        s['接續自'] = f"{p['name']}（第 {off:,} 步）"

    for e, x in zip(entries, exps):
        fix(e, x)


# ------------------------------------------------------------------ evals (per_frame.npz), merged by frame list
class TestSets:
    def __init__(self, dirs, globs):
        self.lock = threading.Lock()
        self.dirs, self.globs = dirs, globs
        self.cache = {}          # dir -> (mtime, dict)
        self.sets = []

    def _load(self, d):
        f = os.path.join(d, 'per_frame.npz')
        mt = os.path.getmtime(f)
        if d in self.cache and self.cache[d][0] == mt:
            return self.cache[d][1]
        with np.load(f, allow_pickle=True) as z:
            pf = {k: z[k] for k in z.files}
        self.cache[d] = (mt, pf)
        return pf

    def refresh(self):
        with self.lock:
            dirs = [(e['name'], e['dir']) for e in self.dirs]
            for g in self.globs:
                for d in sorted(glob.glob(g)):
                    if d not in [x[1] for x in dirs]:
                        dirs.append((os.path.basename(d), d))
            dirs = [(n, d) for n, d in dirs if os.path.exists(os.path.join(d, 'per_frame.npz'))]
            groups = []      # merge evals with identical frame lists
            for n, d in dirs:
                pf = self._load(d)
                key = (pf['match'].astype(str), pf['rally'].astype(str), pf['player'].astype(str), pf['frame'])
                for g in groups:
                    if all(len(a) == len(b) and np.array_equal(a, b) for a, b in zip(g['key'], key)):
                        g['parts'].append((n, d, pf))
                        break
                else:
                    groups.append({'key': key, 'parts': [(n, d, pf)]})
            sets = []
            for g in groups:
                base = g['parts'][0][2]
                data = {k: base[k] for k in ('match', 'rally', 'player', 'frame', 'score', 'ref_accel', 'hard')}
                models, source = {}, {}
                for n, d, pf in g['parts']:
                    for k in pf:
                        if '/' in k:
                            m, met = k.split('/', 1)
                            if m not in source or source[m] == n:
                                models.setdefault(m, {})[met] = pf[k]
                                source[m] = n
                files = np.array([f'{a}/{b}/{c}' for a, b, c in zip(data['match'], data['rally'], data['player'])])
                names, fid = np.unique(files, return_inverse=True)
                sc = data['score'].astype(float)
                ok = np.isfinite(sc)
                edges = np.quantile(sc[ok], np.linspace(0, 1, 11))
                dec = np.full(len(sc), -1)
                dec[ok] = np.clip(np.searchsorted(edges, sc[ok], side='right') - 1, 0, 9)
                sets.append({'id': str(len(sets)), 'name': ' + '.join(p[0] for p in g['parts']),
                             'dirs': [p[1] for p in g['parts']], 'data': data, 'models': models, 'source': source,
                             'file_names': names, 'fid': fid, 'decile': dec, 'n_frames': len(files)})
            self.sets = sets
            return sets

    def get(self, sid):
        for s in self.sets:
            if s['id'] == sid:
                return s
        raise KeyError(sid)


def summary(ts, names):
    d = ts['data']
    masks = {'all': np.ones(ts['n_frames'], bool), 'hard': d['hard'].astype(bool)}
    for m in np.unique(d['match'].astype(str)):
        masks[f'場次 {m}'] = d['match'].astype(str) == m
    for p in np.unique(d['player'].astype(str)):
        masks[f'球員 {p}'] = d['player'].astype(str) == p
    out = {'subsets': list(masks), 'frames': {k: int(v.sum()) for k, v in masks.items()},
           'ref_accel': {k: float(np.nanmean(d['ref_accel'][v])) for k, v in masks.items()}, 'models': {}}
    for n in names:
        if n not in ts['models']:
            continue
        mm = ts['models'][n]
        out['models'][n] = {k: {met: float(np.nanmean(mm[met][v])) for met in METRICS if met in mm} for k, v in masks.items()}
        out['models'][n]['deciles'] = {met: [float(np.nanmean(mm[met][ts['decile'] == i])) for i in range(10)]
                                       for met in ('mpjpe', 'accel_err') if met in mm}
    out['decile_frames'] = [int((ts['decile'] == i).sum()) for i in range(10)]
    return out


def compare(ts, names, ref):
    d = ts['data']
    fid = ts['fid']
    masks = {'all': np.ones(ts['n_frames'], bool), 'hard': d['hard'].astype(bool)}
    out = {}
    R = ts['models'].get(ref)
    if R is None:
        return out
    for n in names:
        if n == ref or n not in ts['models']:
            continue
        A = ts['models'][n]
        res = {}
        for sub, mask in masks.items():
            for met in ('mpjpe', 'pa_mpjpe', 'accel_err'):
                if met in A and met in R:
                    res[f'{sub}/{met}'] = paired(A[met] - R[met], fid, mask)
        diff = A['mpjpe'] - R['mpjpe']
        res['deciles'] = [float(np.nanmean(diff[ts['decile'] == i])) for i in range(10)]
        # per-file mean difference, for the distribution and to pick timelines
        ok = np.isfinite(diff)
        n_f = np.bincount(fid[ok], minlength=len(ts['file_names']))
        tot = np.bincount(fid[ok], diff[ok], minlength=len(ts['file_names']))
        res['per_file'] = (tot / np.maximum(n_f, 1)).tolist()
        out[n] = res
    out['_files'] = ts['file_names'].tolist()
    out['_file_frames'] = np.bincount(fid, minlength=len(ts['file_names'])).tolist()
    return out


def timeline(ts, names, file):
    sel = np.where(ts['file_names'][ts['fid']] == file)[0]
    d = ts['data']
    order = sel[np.argsort(d['frame'][sel])]
    out = {'frame': d['frame'][order], 'score': d['score'][order], 'hard': d['hard'][order], 'models': {}}
    for n in names:
        if n in ts['models']:
            out['models'][n] = {met: ts['models'][n][met][order] for met in ('mpjpe', 'pa_mpjpe', 'accel_err')
                                if met in ts['models'][n]}
    return out


# ------------------------------------------------------------------ http
class App:
    def __init__(self, cfg_path, extra_evals):
        self.cfg_path = cfg_path
        cfg = json.load(open(cfg_path))
        self.tests = TestSets(cfg['evals'] + [{'name': os.path.basename(e.rstrip('/')), 'dir': e} for e in extra_evals],
                              cfg.get('eval_globs', []))

    def experiments(self):
        cfg = json.load(open(self.cfg_path))     # re-read: edits show up without a restart
        exps = [experiment_info(e, cfg.get('launcher_logs', [])) for e in cfg['experiments']]
        chain_parents(cfg['experiments'], exps)
        labels = {x['name']: x['label'] for x in exps}
        for e, x in zip(cfg['experiments'], exps):
            if e.get('base') and e.get('sigma') is not None:
                x['label'] = gauss_name(labels.get(e['base'], e['base']), e['sigma'])
        sets = self.tests.refresh()
        known = {e['name'] for e in exps}
        for s in sets:
            for m in s['models']:
                if m not in known:       # evaluated but not registered: list it anyway
                    exps.append({'name': m, 'label': m, 'group': '其他', 'init': None, 'note': '不在 experiments.json', 'settings': {},
                                 'config': {}, 'val': [], 'step': 0, 'max_steps': None, 'state': 'post',
                                 'val_group': None, 'frames_per_step': None, 'lr_steps': []})
                    known.add(m)
        for e in exps:
            e['tests'] = [s['id'] for s in sets if e['name'] in s['models']]
        groups = cfg.get('groups', []) + sorted({e['group'] for e in exps} - set(cfg.get('groups', [])))
        return {'groups': groups, 'experiments': exps, 'studies': cfg.get('studies', []),
                'tests': [{'id': s['id'], 'name': s['name'], 'dirs': s['dirs'], 'frames': s['n_frames'],
                           'hard': int(s['data']['hard'].sum()), 'models': sorted(s['models'])} for s in sets]}


def make_handler(app):
    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=os.path.join(HERE, 'static'), **kw)

        def log_message(self, fmt, *a):
            pass

        def end_headers(self):
            # static files: make the browser revalidate every time, so an edited app.js is never served stale
            if not self.path.startswith('/api/'):
                self.send_header('Cache-Control', 'no-cache')
            super().end_headers()

        def send_json(self, obj, code=200):
            body = json.dumps(jsonable(obj), ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if not u.path.startswith('/api/'):
                return super().do_GET()
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            names = [n for n in q.get('models', '').split(',') if n]
            try:
                if u.path == '/api/experiments':
                    return self.send_json(app.experiments())
                if not app.tests.sets:
                    app.tests.refresh()
                ts = app.tests.get(q.get('test', '0'))
                if u.path == '/api/summary':
                    return self.send_json(summary(ts, names))
                if u.path == '/api/compare':
                    return self.send_json(compare(ts, names, q['ref']))
                if u.path == '/api/timeline':
                    return self.send_json(timeline(ts, names, q['file']))
                return self.send_json({'error': 'unknown endpoint'}, 404)
            except Exception as ex:      # report to the page instead of dropping the connection
                return self.send_json({'error': f'{type(ex).__name__}: {ex}'}, 500)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--host', default='127.0.0.1', help='127.0.0.1 = only this machine (use VS Code / ssh port forwarding)')
    ap.add_argument('--config', default=os.path.join(HERE, 'experiments.json'))
    ap.add_argument('--eval', nargs='*', default=[], help='extra eval_badminton.py output directories')
    args = ap.parse_args()
    app = App(args.config, args.eval)
    app.tests.refresh()
    for s in app.tests.sets:
        print(f"test set {s['id']}: {s['name']} — {s['n_frames']} frames, {len(s['models'])} models")
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f'serving on http://{args.host}:{args.port}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
