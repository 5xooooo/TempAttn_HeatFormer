"""The options that reproduce the earlier badminton fine-tune: triangulated ('pgt') alignment,
trainable GCEstimator, attention switch. Needs a GPU in practice."""
import os
import unittest

import torch

import common
from lib.dataset.badminton import build_badminton_dataset
from lib.dataset.badminton_sequence import stack_time
from lib.models.build import build_heatformer, build_submodules
from lib.models.HeatFormer_pseudo_gt import HeatFormerEncoderDecoder as OfficialPseudoGT
from lib.models.HeatFormer_temporal import HeatFormerTemporal, load_heatformer_state_dict

ATOL = 1e-5
KEYS = ('pose', 'betas', 'cam', 'verts', 'regress_joints')


def setUpModule():
    """The official pseudo-gt model and HeatFormerTemporal on the same sub-modules and weights."""
    global cfg, official, ours, target
    torch.manual_seed(0)
    cfg = common.get_cfg(**{'MODEL.TEMPORAL.ALIGN': 'pgt', 'MODEL.TEMPORAL.TRAIN_GCESTIMATOR': True,
                            'MODEL.TEMPORAL.ATTENTION': False, 'DATASET.SPLIT.VAL_PER_RALLY': 1})
    sub = build_submodules(cfg)
    official = OfficialPseudoGT(cfg=cfg, query_type=cfg.MODEL.QUERY_TYPE, **sub).to(cfg.DEVICE)
    ours = HeatFormerTemporal(cfg=cfg, query_type=cfg.MODEL.QUERY_TYPE, **sub).to(cfg.DEVICE)
    if common.HAS_CKPT:
        official.load_state_dict(torch.load(os.environ['HEATFORMER_CKPT'], map_location='cpu')['model'], strict=True)
    load_heatformer_state_dict(ours, official.state_dict())
    official.eval()
    ours.eval()
    ds = build_badminton_dataset(cfg, 'val')
    target = common.to_device(stack_time([ds[0], ds[1]]))      # 2 frames, (2, V, ...)


class PseudoGtTest(unittest.TestCase):
    def test_same_output_as_official_pseudo_gt_model(self):
        with torch.no_grad():
            ref = official(common.clone(target))
            out = ours(common.clone(target))
        self.assertEqual(len(ref), len(out))
        worst = 0.0
        for r, o in zip(ref, out):
            for k in KEYS:
                self.assertTrue(torch.isfinite(o[k]).all(), k)
                worst = max(worst, float((r[k] - o[k]).abs().max()))
                self.assertTrue(torch.allclose(r[k], o[k], atol=ATOL, rtol=0), k)
            self.assertTrue(torch.equal(r['pgt'], o['pgt']))
        print(f'\n  pgt alignment vs official HeatFormer_pseudo_gt: max |diff| = {worst:.2e}')

    def test_pgt_needs_the_temporal_class(self):
        bad = common.get_cfg(**{'MODEL.TEMPORAL.ENABLE': False, 'MODEL.TEMPORAL.ALIGN': 'pgt'})
        with self.assertRaises(AssertionError):
            build_heatformer(bad, load_pretrained=False, submodules={})


class AttentionSwitchTest(unittest.TestCase):
    def test_attention_off_ignores_the_temporal_layer(self):
        self.assertFalse(ours.temporal.enable)
        saved = ours.temporal.proj_out.weight.detach().clone()
        try:
            torch.nn.init.normal_(ours.temporal.proj_out.weight, std=0.02)
            with torch.no_grad():
                a = ours(common.clone(target), seq_len=2)[-1]
                b = ours(common.clone(target))[-1]
                ours.temporal.enable = True
                c = ours(common.clone(target), seq_len=2)[-1]
            self.assertTrue(torch.equal(a['pose'], b['pose']))
            self.assertFalse(torch.allclose(a['pose'], c['pose'], atol=ATOL))
        finally:
            ours.temporal.enable = False
            ours.temporal.proj_out.weight.data.copy_(saved)


class GCEstimatorTest(unittest.TestCase):
    def grad_of_gcestimator(self):
        """Sum of |gradient| over the GCEstimator parameters for a loss on the global orientation."""
        ours.train()
        try:
            ours.zero_grad()
            preds = ours(common.clone(target))
            preds[-1]['pose'][:, :6].sum().backward()
            return sum(float(p.grad.abs().sum()) for p in ours.GCEstimator.parameters() if p.grad is not None)
        finally:
            ours.zero_grad()
            ours.eval()

    def test_trainable_gcestimator_gets_gradients_and_train_mode(self):
        ours.train()
        self.assertNotIn('GCEstimator', ours.frozen_modules())
        self.assertTrue(ours.GCEstimator.training)
        self.assertFalse(ours.fuser.training)
        self.assertFalse(ours.img_backbone.training)
        ours.eval()
        self.assertGreater(self.grad_of_gcestimator(), 0.0)

    def test_frozen_gcestimator_gets_no_gradient(self):
        ours.train_gcestimator = False
        try:
            ours.train()
            self.assertIn('GCEstimator', ours.frozen_modules())
            self.assertFalse(ours.GCEstimator.training)
            ours.eval()
            self.assertEqual(self.grad_of_gcestimator(), 0.0)
        finally:
            ours.train_gcestimator = True


if __name__ == '__main__':
    unittest.main()
