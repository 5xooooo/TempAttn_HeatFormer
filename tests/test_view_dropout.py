"""Smoothness loss, view dropout and the missing-camera test (lib/utils/view_dropout.py,
train_badminton.smooth_loss / forward, HeatFormerTemporal.set_fuser_views). Needs a GPU in practice."""
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

import common
import train_badminton as tb
from lib.dataset.badminton_sequence import build_badminton_sequence_dataset
from lib.models.adafuse_for_eval_mm import get_multiview_pose_net
from lib.models.build import build_heatformer
from lib.utils.temporal_utils import fold_time
from lib.utils.view_dropout import drop_position, n_views, sample_dropout, select_views

T = 4
GROUPS_3 = '[[0,4,9],[1,5,8]]'
GROUPS_2 = '[[0,9],[1,8]]'          # GROUPS_3 without its middle camera
ATOL = 1e-4


def three_view_cfg(**kw):
    return common.get_cfg(**{'MODEL.TEMPORAL.SEQ_LEN': T, 'MODEL.TEMPORAL.ALIGN': 'pgt',
                             'DATASET.NUM_VIEWS': 3, 'DATASET.VIEW_GROUPS': GROUPS_3,
                             'DATASET.SPLIT.VAL_PER_RALLY': 1, **kw})


def as_loader_batch(t):
    """(T, V, ...) window -> (1, T, V, ...) as a DataLoader returns it (meta left out)."""
    t = common.clone({k: v for k, v in t.items() if k != 'meta'})
    return {k: ({kk: vv[None] for kk, vv in v.items()} if isinstance(v, dict) else v[None]) for k, v in t.items()}


def first_window(cfg):
    ds = build_badminton_sequence_dataset(cfg, 'val')
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)))
    return fold_time(common.to_device(batch))[0]                 # (T, V, ...)


def setUpModule():
    global cfg, model, target
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = three_view_cfg()
    model = build_heatformer(cfg)            # official weights when HEATFORMER_CKPT is set
    model.eval()
    target = first_window(cfg)
    print(f'\n[{"real" if common.HAS_DATA else "FAKE"} data, '
          f'{"checkpoint" if common.HAS_CKPT else "RANDOM"} weights, {cfg.DEVICE}]')


def take(x, a, b):
    return {k: take(v, a, b) for k, v in x.items()} if isinstance(x, dict) else x[a:b]


class SelectViewsTest(unittest.TestCase):
    def test_every_tensor_keeps_the_chosen_cameras(self):
        t = dict(common.clone(target), meta={'view_ids': torch.tensor([[0, 4, 9]]), 'match': ['m']})
        out = select_views(t, [0, 2])
        self.assertEqual(n_views(out), 2)
        for k in ('inp', 'ad_inp', 'c_3d', 'joints_vis', 'pose_c', 'verts', 'aug_trans', 'trans_ad'):
            torch.testing.assert_close(out[k], t[k][:, [0, 2]], msg=k)
        for k in ('R', 't', 'K'):
            torch.testing.assert_close(out['camera_param'][k], t['camera_param'][k][:, [0, 2]], msg=k)
        self.assertEqual(out['meta']['view_ids'].tolist(), [[0, 9]])
        self.assertEqual(out['meta']['match'], ['m'])
        self.assertEqual(n_views(t), 3, 'the input must not be modified')

    def test_drop_position(self):
        self.assertEqual(drop_position(3, 1), [0, 2])
        self.assertRaises(AssertionError, drop_position, 3, 3)
        self.assertRaises(AssertionError, drop_position, 2, 0)   # one camera left: cannot triangulate


class SampleDropoutTest(unittest.TestCase):
    def test_probability_and_choice(self):
        rng = np.random.default_rng(0)
        self.assertTrue(all(sample_dropout(3, 0.0, 1, rng) is None for _ in range(100)))
        draws = [sample_dropout(3, 0.5, 1, rng) for _ in range(4000)]
        dropped = [d for d in draws if d is not None]
        self.assertAlmostEqual(len(dropped) / len(draws), 0.5, delta=0.03)
        self.assertTrue(all(len(d) == 2 for d in dropped))
        removed = [({0, 1, 2} - set(d)).pop() for d in dropped]
        for v in range(3):                                         # every camera is removed about equally often
            self.assertAlmostEqual(removed.count(v) / len(removed), 1 / 3, delta=0.04)

    def test_keeps_at_least_two_cameras(self):
        rng = np.random.default_rng(0)
        self.assertEqual(len(sample_dropout(3, 1.0, 5, rng)), 2)
        self.assertIsNone(sample_dropout(2, 1.0, 1, rng))


class FuserViewsTest(unittest.TestCase):
    @torch.no_grad()
    def test_same_as_a_fuser_built_for_two_cameras(self):
        """set_fuser_views(2) on the 3-camera fuser == a fuser built with NUM_VIEWS 2 (same weights)."""
        cfg2 = three_view_cfg(**{'DATASET.NUM_VIEWS': 2, 'DATASET.VIEW_GROUPS': GROUPS_2})
        fuser2 = get_multiview_pose_net(model.fuser.resnet, cfg2).to(cfg.DEVICE).eval()
        t2 = select_views(take(target, 0, 2), [0, 2])
        ref = fuser2(common.clone(t2))
        model.set_fuser_views(2)
        out = model.fuser(common.clone(t2))
        for k in ('j2d_ScoreFuse', 'j3d_ScoreFuse', 'j2d_NoFuse', 'j3d_NoFuse'):
            torch.testing.assert_close(out[k], ref[k], atol=ATOL, rtol=0, msg=k)

    @torch.no_grad()
    def test_count_follows_the_input(self):
        """3 -> 2 -> 3 cameras: the 3-camera result is unchanged after a 2-camera call."""
        t3 = take(target, 0, 2)
        a = model.run_fuser(common.clone(t3))
        model.run_fuser(select_views(common.clone(t3), [0, 1]))
        b = model.run_fuser(common.clone(t3))
        torch.testing.assert_close(a['j3d_ScoreFuse'], b['j3d_ScoreFuse'])


class DroppedCameraModelTest(unittest.TestCase):
    @torch.no_grad()
    def test_dropping_a_camera_equals_data_without_it(self):
        """Model on 3 cameras minus the middle one == model on data built with only the other two."""
        out = model(select_views(common.clone(target), [0, 2]), seq_len=T)[-1]
        ref_target = first_window(three_view_cfg(**{'DATASET.NUM_VIEWS': 2, 'DATASET.VIEW_GROUPS': GROUPS_2}))
        torch.testing.assert_close(ref_target['c_3d'], target['c_3d'][:, [0, 2]], msg='not the same window')
        ref = model(common.clone(ref_target), seq_len=T)[-1]
        self.assertEqual(out['regress_joints'].shape[0], T * 2)
        for k in ('pose', 'betas', 'regress_joints', 'verts'):
            torch.testing.assert_close(out[k], ref[k], atol=ATOL, rtol=0, msg=k)


class SmoothLossTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.B, self.V = 2, 3
        self.gt = torch.randn(self.B * T, self.V, 17, 3, generator=g)
        self.target = {'c_3d': self.gt}

    def preds(self, joints):
        return {'regress_joints': joints.reshape(-1, 17, 3)}   # rows (b t v)

    def test_zero_for_the_ground_truth_and_for_shifts(self):
        self.assertEqual(float(tb.smooth_loss(self.preds(self.gt), self.target, T)), 0.0)
        # a translation that moves linearly in time has no acceleration, and the root is removed anyway
        t = torch.arange(T, dtype=torch.float32).repeat(self.B).view(-1, 1, 1, 1)
        shifted = self.gt + 0.3 + 0.1 * t
        self.assertLess(float(tb.smooth_loss(self.preds(shifted), self.target, T)), 1e-6)

    def test_penalises_jitter_with_a_gradient(self):
        g = torch.Generator().manual_seed(1)
        jitter = self.gt.clone()
        jitter[..., 1:, :] += 0.01 * torch.randn(jitter[..., 1:, :].shape, generator=g)
        jitter.requires_grad_(True)
        loss = tb.smooth_loss(self.preds(jitter), self.target, T)
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        self.assertGreater(float(jitter.grad.abs().sum()), 0.0)


class TrainStepTest(unittest.TestCase):
    def test_dropout_and_smooth_in_one_training_step(self):
        cfg_t = three_view_cfg(**{'LOSS.SMOOTH': 1.0, 'TRAIN.VIEW_DROPOUT.PROB': 1.0})
        batch = as_loader_batch(target)
        tb.set_train_mode(model)
        try:
            preds_all, t, T_ = tb.forward(model, cfg_t, batch, np.random.default_rng(0))
            self.assertEqual(T_, T)
            self.assertEqual(n_views(t), 2)
            loss, parts = tb.compute_loss(model, cfg_t, preds_all, t, T_)
            self.assertIn('smooth', parts)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            grads = [p.grad for _, p in tb.trainable_parameters(model) if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
        finally:
            model.zero_grad(set_to_none=True)
            model.eval()

    def test_validation_keeps_every_camera(self):
        cfg_t = three_view_cfg(**{'TRAIN.VIEW_DROPOUT.PROB': 1.0})
        batch = as_loader_batch(target)
        with torch.no_grad():
            _, t, _ = tb.forward(model, cfg_t, batch)              # no rng: validation
        self.assertEqual(n_views(t), 3)


if __name__ == '__main__':
    unittest.main()
