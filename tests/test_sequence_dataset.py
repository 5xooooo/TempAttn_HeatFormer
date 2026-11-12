import unittest

import torch
from torch.utils.data import DataLoader

import common
from lib.dataset.badminton_sequence import build_badminton_sequence_dataset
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
        cls.cfg = common.get_cfg(**{'MODEL.TEMPORAL.SEQ_LEN': T, 'MODEL.TEMPORAL.WINDOW_STRIDE': 4})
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
        self.assertEqual(meta['view_ids'].tolist(), list(self.cfg.DATASET.USE_VIEWS))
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

    def test_split_is_by_match(self):
        val = {f['match'] for f in self.ds.frame_dataset.files}
        train = {f['match'] for f in build_badminton_sequence_dataset(self.cfg, 'train').frame_dataset.files}
        test = {f['match'] for f in build_badminton_sequence_dataset(self.cfg, 'test').frame_dataset.files}
        self.assertFalse(val & train)
        self.assertFalse(val & test)
        self.assertFalse(train & test)
        self.assertTrue(val and train and test)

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


if __name__ == '__main__':
    unittest.main()
