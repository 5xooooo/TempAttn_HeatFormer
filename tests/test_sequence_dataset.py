import unittest

import torch
from torch.utils.data import DataLoader

import common
from lib.dataset.badminton import FakeBadmintonDataset, build_badminton_dataset, view_groups
from lib.dataset.badminton_sequence import BadmintonSequenceDataset, build_badminton_sequence_dataset
from lib.utils.temporal_utils import fold_time, unfold_time

T, V, B = 8, 5, 2
EXPECTED = {   # per-frame shapes after the (T, V) axes
    'inp': (3, 384, 384), 'ad_inp': (3, 256, 256), 'trans_ad': (2, 3), 'aug_trans': (3, 3),
    'joints_vis': (17,), 'c_3d': (17, 3), 'c_2d_trans': (17, 2), 'pose_c': (72,), 'shape_c': (10,),
    'verts': (6890, 3),
}
EXPECTED_CAM = {'R': (3, 3), 't': (3,), 'K': (3, 3)}


class SequenceDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = common.get_cfg(**{'MODEL.TEMPORAL.SEQ_LEN': T, 'MODEL.TEMPORAL.WINDOW_STRIDE': 4,
                                    'DATASET.SPLIT.VAL_PER_RALLY': 0})   # all windows of the val rallies
        cls.ds = build_badminton_sequence_dataset(cls.cfg, 'val')
        print(f'\n[{"real" if common.HAS_DATA else "FAKE"} data] {len(cls.ds)} windows, '
              f'{len(cls.ds.frame_dataset.files)} rallies')

    def check_shapes(self, target, lead):
        for k, shape in EXPECTED.items():
            self.assertEqual(tuple(target[k].shape), lead + shape, k)
        for k, shape in EXPECTED_CAM.items():
            self.assertEqual(tuple(target['camera_param'][k].shape), lead + shape, k)

    def test_single_sample(self):
        self.assertGreater(len(self.ds), 0)
        target = self.ds[0]
        self.check_shapes(target, (T, V))
        meta = target['meta']
        self.assertEqual(tuple(meta['frame_indices'].shape), (T,))
        self.assertIn(meta['view_ids'].tolist(), view_groups(self.cfg))
        self.assertIsInstance(meta['match'], str)
        self.assertIsInstance(meta['rally'], str)
        for k, v in target.items():
            if torch.is_tensor(v):
                self.assertTrue(torch.isfinite(v).all(), k)

    def test_views_constant_over_time(self):
        cam = self.ds[0]['camera_param']
        for k in cam:
            self.assertTrue((cam[k] == cam[k][:1]).all(), k)

    def test_dataloader_batch(self):
        loader = DataLoader(self.ds, batch_size=B, shuffle=False, num_workers=0)
        target = next(iter(loader))
        self.check_shapes(target, (B, T, V))
        self.assertEqual(tuple(target['meta']['frame_indices'].shape), (B, T))
        self.assertEqual(tuple(target['meta']['view_ids'].shape), (B, V))
        self.assertEqual(len(target['meta']['match']), B)

        folded, t = fold_time(target)
        self.assertEqual(t, T)
        self.check_shapes(folded, (B * T, V))
        self.assertIs(folded['meta'], target['meta'])
        # order is (b t): rows 0..T-1 of the folded batch are sequence 0
        self.assertTrue(torch.equal(folded['c_3d'][:T], target['c_3d'][0]))
        back = unfold_time(folded, T)
        self.assertTrue(torch.equal(back['inp'], target['inp']))
        self.assertTrue(torch.equal(back['camera_param']['K'], target['camera_param']['K']))
        # model outputs are (B*T*V, ...)
        self.assertEqual(tuple(unfold_time(torch.zeros(B * T * V, 144), T, n_view=V).shape), (B, T, V, 144))

    def test_windows_stay_inside_one_rally(self):
        files = self.ds.frame_dataset.files
        for fi, ks in self.ds.windows:
            self.assertEqual(len(ks), T)
            frames = [int(files[fi]['frames'][k]) for k in ks]
            steps = {b - a for a, b in zip(frames, frames[1:])}
            self.assertEqual(steps, {int(files[fi]['stride'])}, f'{files[fi]["match"]}/{files[fi]["rally"]}: {frames}')

    def test_splits_do_not_overlap(self):
        """Test matches are separate matches; val rallies never appear in the train split."""
        def names(split):
            files = build_badminton_sequence_dataset(self.cfg, split).frame_dataset.files
            return {f['match'] for f in files}, {(f['match'], f['rally']) for f in files}
        (val_m, val_r), (train_m, train_r), (test_m, test_r) = names('val'), names('train'), names('test')
        self.assertFalse(val_r & train_r)
        self.assertFalse(test_m & train_m)
        self.assertFalse(test_m & val_m)
        self.assertTrue(val_r and train_r and test_r)

    def test_val_per_rally_limits_samples(self):
        cfg = common.get_cfg(**{'DATASET.SPLIT.VAL_PER_RALLY': 2})
        frames = build_badminton_dataset(cfg, 'val')
        per_file = {}
        for fi, _ in frames.samples:
            per_file[fi] = per_file.get(fi, 0) + 1
        windows = build_badminton_sequence_dataset(cfg, 'val', seq_len=T, window_stride=4)
        per_file_w = {}
        for fi, _ in windows.windows:
            per_file_w[fi] = per_file_w.get(fi, 0) + 1
        if common.HAS_DATA:      # the fake data has no rally list; its val split is not thinned
            self.assertEqual(max(per_file.values()), 2)
            self.assertEqual(max(per_file_w.values()), 2)
        self.assertGreater(len(windows), 0)

    @unittest.skipUnless(common.HAS_DATA, 'needs the real crops')
    def test_both_players_with_their_own_cameras(self):
        files = self.ds.frame_dataset.files
        self.assertEqual({f['player'] for f in files}, {0, 1})
        for f in files:
            self.assertEqual(f['use_views'], view_groups(self.cfg)[f['player']])
            self.assertEqual(f['cams'][f['view_idx']].tolist(), f['use_views'])

    @unittest.skipUnless(common.HAS_DATA, 'needs the real crops')
    def test_jitter_only_when_asked(self):
        plain = build_badminton_dataset(self.cfg, 'train', rallies=self.train_rally())
        jittered = build_badminton_dataset(self.cfg, 'train', rallies=self.train_rally(), augment=True)
        self.assertFalse(plain.augment)
        self.assertTrue(jittered.augment)
        self.assertTrue(torch.equal(plain[0]['trans_ad'], plain[0]['trans_ad']))
        self.assertFalse(torch.equal(plain[0]['trans_ad'], jittered[0]['trans_ad']))
        self.assertTrue(torch.equal(plain[0]['c_3d'], jittered[0]['c_3d']))      # the ground truth does not move

    def train_rally(self):
        import os
        root = os.environ['BADMINTON_CROPS_ROOT']
        match = sorted(d for d in os.listdir(root) if d not in self.cfg.DATASET.SPLIT.TEST)[0]
        held_out = {f'{f["match"]}/{f["rally"]}' for f in self.ds.frame_dataset.files}
        rally = sorted({p[:-6] for p in os.listdir(os.path.join(root, match)) if p.endswith('.npz')}
                       - {r.split('/')[1] for r in held_out if r.startswith(match + '/')})[0]
        return [f'{match}/{rally}']

    def test_cover_tail_reaches_every_frame(self):
        ds = build_badminton_sequence_dataset(self.cfg, 'val', cover_tail=True)
        covered = {(fi, k) for fi, ks in ds.windows for k in ks}
        long_enough = {(fi, k) for fi, ks in self.ds.windows for k in ks}
        self.assertTrue(long_enough <= covered)
        per_file = {}
        for fi, ks in ds.windows:
            per_file[fi] = max(per_file.get(fi, -1), ks[-1])
        for fi, ks in self.ds.windows:   # regular grid may stop before the end, cover_tail may not
            self.assertGreaterEqual(per_file[fi], ks[-1])


class FrameGapTest(unittest.TestCase):
    """MODEL.TEMPORAL.FRAME_GAP: windows with the training spacing on denser crops (only frame numbers are used)."""

    def windows(self, stride, frame_gap, cover_tail=False):
        fake = FakeBadmintonDataset(frames_per_rally=60, stride=stride)
        ds = BadmintonSequenceDataset(fake, seq_len=T, window_stride=4, cover_tail=cover_tail, frame_gap=frame_gap)
        return fake, ds

    def frames(self, fake, fi, ks):
        return [int(fake.files[fi]['frames'][k]) for k in ks]

    def test_zero_is_the_crop_stride(self):
        _, a = self.windows(stride=5, frame_gap=0)
        _, b = self.windows(stride=5, frame_gap=5)
        self.assertGreater(len(a.windows), 0)
        self.assertEqual(a.windows, b.windows)

    def test_gap_on_stride_one_crops(self):
        fake, ds = self.windows(stride=1, frame_gap=5)
        self.assertGreater(len(ds.windows), 0)
        for fi, ks in ds.windows:
            f = self.frames(fake, fi, ks)
            self.assertEqual(len(f), T)
            self.assertTrue(all(b - a == 5 for a, b in zip(f, f[1:])), f)

    def test_gap_with_cover_tail_reaches_every_frame(self):
        fake, ds = self.windows(stride=1, frame_gap=5, cover_tail=True)
        covered = {(fi, k) for fi, ks in ds.windows for k in ks}
        for fi, meta in enumerate(fake.files):
            if len(meta['frames']) >= 5 * (T - 1) + 5:   # each of the 5 chains is at least T long
                self.assertEqual({k for f, k in covered if f == fi}, set(range(len(meta['frames']))), fi)

    def test_gap_must_be_a_multiple_of_the_stride(self):
        with self.assertRaises(AssertionError):
            self.windows(stride=5, frame_gap=7)


if __name__ == '__main__':
    unittest.main()
