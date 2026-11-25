"""Tests for the evaluation code (lib/eval, eval_badminton.py). CPU only, no data needed:
    python -m unittest discover -s tests -p 'test_eval_metrics.py' -v
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import eval_badminton  # noqa: E402
from lib.eval import metrics as M  # noqa: E402
from lib.eval.hard_frames import hard_mask, hard_threshold  # noqa: E402
from lib.eval.smoothing import gaussian_smooth  # noqa: E402
from lib.utils.eval_utils import compute_similarity_transform  # noqa: E402
from tools.compare_models import paired  # noqa: E402

rng = np.random.default_rng(0)


def random_rotation():
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


class TestPositionErrors(unittest.TestCase):
    def test_mpjpe_zero_and_offset(self):
        ref = rng.normal(size=(4, 2, 17, 3))
        self.assertTrue(np.allclose(M.mpjpe(ref, ref), 0))
        self.assertTrue(np.allclose(M.mpjpe(ref + 5.0, ref), 0))          # global shift: root-relative
        pred = ref.copy()
        pred[..., 1:, 0] += 0.01                                           # 1 cm on every non-root joint
        self.assertTrue(np.allclose(M.mpjpe(pred, ref), 10 * 16 / 17))

    def test_procrustes_matches_reference_implementation(self):
        for _ in range(5):
            a, b = rng.normal(size=(17, 3)), rng.normal(size=(17, 3))
            self.assertTrue(np.allclose(M.procrustes_align(a[None], b[None])[0],
                                        compute_similarity_transform(a, b), atol=1e-6))

    def test_pa_mpjpe_invariant_to_similarity(self):
        ref = rng.normal(size=(3, 17, 3))
        pred = 1.7 * np.einsum('ij,nkj->nki', random_rotation(), ref) + 0.3
        self.assertTrue(np.allclose(M.pa_mpjpe(pred, ref), 0, atol=1e-6))
        self.assertGreater(M.mpjpe(pred, ref).min(), 1)


class TestAcceleration(unittest.TestCase):
    def test_segments(self):
        segs = M.segments([0, 5, 10, 20, 25, 30, 35], 5)
        self.assertEqual([s.tolist() for s in segs], [[0, 1, 2], [3, 4, 5, 6]])
        self.assertEqual(M.frame_step([0, 5, 10, 20, 25]), 5)

    def test_constant_acceleration_in_mm_per_s2(self):
        frames = np.arange(0, 50, 5)                                       # 10 samples, dt = 0.1 s
        t = frames / M.FPS
        x = np.zeros((len(t), 1, 17, 3))
        x[:, 0, 1:, 1] = (0.5 * 2.0 * t ** 2)[:, None]                     # non-root joints: a = 2 m/s^2
        a = M.accel(x, frames)
        self.assertTrue(np.isnan(a[[0, -1]]).all())
        self.assertTrue(np.allclose(a[1:-1], 2000 * 16 / 17))              # root fixed, 16 of 17 joints move
        self.assertTrue(np.allclose(M.accel_error(x, x, frames)[1:-1], 0))

    def test_linear_motion_and_gaps(self):
        frames = np.array([0, 5, 10, 15, 40, 45, 50])
        x = np.zeros((len(frames), 17, 3))
        x[:, 1:, 0] = frames[:, None] * 0.01                               # constant velocity
        a = M.accel(x, frames, step=5)
        self.assertTrue(np.allclose(a[[1, 2, 5]], 0))
        self.assertTrue(np.isnan(a[[0, 3, 4, 6]]).all())                   # rally ends and the gap 15 -> 40


class TestSmoothingAndHardFrames(unittest.TestCase):
    def test_gaussian_keeps_constant_and_respects_gaps(self):
        frames = np.array([0, 5, 10, 15, 100, 105, 110])
        x = np.ones((7, 2, 17, 3))
        x[4:] = 5.0                                                        # level change exactly at the gap
        y = gaussian_smooth(x, frames, sigma=2)
        self.assertTrue(np.allclose(y, x))                                 # no mixing across the gap
        noisy = x + rng.normal(scale=0.1, size=x.shape)
        self.assertLess(np.abs(gaussian_smooth(noisy, frames, 2) - x).mean(), np.abs(noisy - x).mean())
        self.assertTrue(np.array_equal(gaussian_smooth(noisy, frames, 0), noisy))

    def test_hard_fraction(self):
        scores = np.r_[np.arange(100.0), np.nan]
        mask = hard_mask(scores, hard_threshold(scores, 0.1))
        self.assertEqual(mask.sum(), 10)
        self.assertTrue(mask[90:100].all() and not mask[-1])


def naive_accel(joints, frames, step, fps=M.FPS, root_rel=True, ref=None):
    """Frame-by-frame loop, written independently of lib/eval: |a| (or |a - a_ref|) per frame and view."""
    pos = {int(f): i for i, f in enumerate(frames)}
    dt = step / fps
    out = np.full(joints.shape[:2], np.nan)
    for i, f in enumerate(frames):
        if f - step not in pos or f + step not in pos:
            continue
        a, b = pos[f - step], pos[f + step]
        for v in range(joints.shape[1]):
            def acc(x):
                x = x[[a, i, b], v]
                if root_rel:
                    x = x - x[:, :1]
                return (x[0] - 2 * x[1] + x[2]) / dt ** 2
            d = acc(joints) if ref is None else acc(joints) - acc(ref)
            out[i, v] = np.mean([np.sqrt((d[j] ** 2).sum()) for j in range(17)]) * 1000
    return out


class TestAgainstNaiveLoops(unittest.TestCase):
    """Random poses with gaps; the vectorised metrics must equal plain loops."""
    def setUp(self):
        self.frames = np.array([0, 5, 10, 15, 20, 35, 40, 45, 55, 60, 65, 70])
        self.ref = rng.normal(size=(len(self.frames), 3, 17, 3))
        self.pred = self.ref + 0.05 * rng.normal(size=self.ref.shape)

    def test_accel_and_accel_error(self):
        for root_rel in (True, False):
            a = M.accel(self.pred, self.frames, root_rel=root_rel)
            self.assertTrue(np.allclose(a, naive_accel(self.pred, self.frames, 5, root_rel=root_rel), equal_nan=True))
        e = M.accel_error(self.pred, self.ref, self.frames)
        self.assertTrue(np.allclose(e, naive_accel(self.pred, self.frames, 5, ref=self.ref), equal_nan=True))
        defined = ~np.isnan(e[:, 0])
        self.assertEqual(defined.tolist(), [False, True, True, True, False, False, True, False,
                                            False, True, True, False])

    def test_mpjpe_loop(self):
        n, v = self.ref.shape[:2]
        loop = np.zeros((n, v))
        for i in range(n):
            for k in range(v):
                p = self.pred[i, k] - self.pred[i, k, 0]
                r = self.ref[i, k] - self.ref[i, k, 0]
                loop[i, k] = np.mean([np.linalg.norm(p[j] - r[j]) for j in range(17)]) * 1000
        self.assertTrue(np.allclose(M.mpjpe(self.pred, self.ref), loop))

    def test_sanity(self):
        f, ref, pred = self.frames, self.ref, self.pred
        self.assertTrue(np.allclose(M.nanmean(M.accel_error(ref, ref, f)), 0))       # reference vs itself
        shift = pred + np.array([3.0, -1.0, 2.0])                                    # global shift
        self.assertTrue(np.allclose(M.mpjpe(shift, ref), M.mpjpe(pred, ref)))
        self.assertTrue(np.allclose(M.accel(shift, f), M.accel(pred, f), equal_nan=True))
        accels = [M.nanmean(M.accel(gaussian_smooth(pred, f, s), f)) for s in (0, 0.5, 1, 2)]
        self.assertTrue(all(a > b for a, b in zip(accels, accels[1:])), accels)      # more smoothing, less accel
        self.assertTrue((M.pa_mpjpe(pred, ref) <= M.mpjpe(pred, ref) + 1e-6).all())  # alignment only helps
        mirrored = ref * np.array([-1.0, 1.0, 1.0])                                  # reflection is not allowed
        self.assertGreater(M.pa_mpjpe(mirrored, ref).mean(), 1)


class TestPairedComparison(unittest.TestCase):
    def test_files_weigh_equally_and_nan_is_ignored(self):
        diff = np.array([-1.0, -1.0, -1.0, np.nan, 2.0])                   # file 0: -1 (3 frames), file 1: +2 (1 frame)
        r = paired(diff, np.array([0, 0, 0, 1, 1]), np.ones(5, bool))
        self.assertAlmostEqual(r['frames'], -0.25)
        self.assertAlmostEqual(r['files'], 0.5)
        self.assertEqual((r['better'], r['n_files']), (0.5, 2))
        self.assertLessEqual(r['lo'], r['files'])
        self.assertGreaterEqual(r['hi'], r['files'])

    def test_mask_drops_whole_files(self):
        diff = np.array([-1.0, -1.0, 5.0])
        r = paired(diff, np.array([0, 0, 1]), np.array([True, True, False]))
        self.assertEqual((r['files'], r['n_files'], r['better']), (-1.0, 1, 1.0))
        with self.assertRaises(ValueError):
            paired(np.full(2, np.nan), np.array([0, 1]), np.ones(2, bool))


class TestEvaluate(unittest.TestCase):
    def fake(self, frames, noise):
        n = len(frames)
        gt = rng.normal(size=(n, 3, 17, 3))
        return {'frame_indices': np.asarray(frames), 'view_ids': np.array([0, 4, 9]),
                'gt_joints': gt, 'joints': gt + noise * rng.normal(size=gt.shape)}

    def test_common_frames_and_summary(self):
        key, key2 = ('m', '1_01_00', 0), ('m', '1_01_01', 0)
        perfect = self.fake(np.arange(0, 100, 5), 0.0)
        noisy = dict(perfect, joints=perfect['gt_joints'] + 0.01 * rng.normal(size=perfect['gt_joints'].shape))
        part = {k: (v if k == 'view_ids' else v[4:]) for k, v in noisy.items()}      # missing first 4 frames
        preds = {'a': {key: perfect, key2: self.fake(np.arange(0, 20, 5), 0)},     # key2 only in 'a'
                 'b': {key: part}}
        per_frame, summary = eval_badminton.evaluate(preds, smooth=['b:1'], log=lambda *_: None)
        self.assertEqual(len(per_frame['frame']), 16)                    # common frames of the shared key
        rows = {(r['model'], r['subset']): r for r in summary}
        self.assertAlmostEqual(rows[('a', 'all')]['mpjpe'], 0, places=6)
        self.assertGreater(rows[('b', 'all')]['mpjpe'], 1)
        self.assertLess(rows[('b+gauss1', 'all')]['accel'], rows[('b', 'all')]['accel'])
        self.assertEqual(rows[('a', 'hard')]['frames'], 2)                # 10 % of 14 frames with accel -> 2

    def test_models_with_different_cameras(self):
        """A 5-view model is scored only in the cameras of the 3-view model; its extra cameras,
        even with a huge error, must not change its scores."""
        key = ('m', '1_01_00', 0)
        frames = np.arange(0, 60, 5)
        gt5 = rng.normal(size=(len(frames), 5, 17, 3))                    # cameras 0, 2, 4, 7, 9
        pred5 = gt5 + 0.01 * rng.normal(size=gt5.shape)
        pred5[:, [1, 3]] += rng.normal(size=(len(frames), 2, 17, 3))      # cameras 2, 7: very wrong
        five = {'frame_indices': frames, 'view_ids': np.array([0, 2, 4, 7, 9]), 'gt_joints': gt5, 'joints': pred5}
        three = {k: (np.array([0, 4, 9]) if k == 'view_ids' else (v if k == 'frame_indices' else v[:, [0, 2, 4]]))
                 for k, v in five.items()}                                 # same predictions in cameras 0, 4, 9
        per_frame, summary = eval_badminton.evaluate({'v3': {key: three}, 'v5': {key: five}},
                                                     log=lambda *_: None)
        for m in eval_badminton.METRICS:
            self.assertTrue(np.allclose(per_frame[f'v3/{m}'], per_frame[f'v5/{m}'], equal_nan=True), m)
        self.assertLess(per_frame['v5/mpjpe'].max(), 30)

    def test_main_writes_files(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('a', 'b'):
                os.makedirs(os.path.join(d, name, 'm'))
                np.savez(os.path.join(d, name, 'm', '1_01_00_0.npz'), **self.fake(np.arange(0, 60, 5), 0.01))
            out = os.path.join(d, 'eval')
            eval_badminton.main(['--pred', f'a={d}/a', f'b={d}/b', '--out', out, '--smooth', 'a:1'])
            for f in ('summary.csv', 'summary.md', 'per_frame.npz', 'args.json'):
                self.assertTrue(os.path.exists(os.path.join(out, f)), f)


if __name__ == '__main__':
    unittest.main()
