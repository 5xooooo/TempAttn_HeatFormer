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
