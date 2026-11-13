"""Model tests. Need a GPU in practice (ViT-H + ResNet-152); they also run on CPU, slowly."""
import os
import unittest

import torch
from torch.utils.data import DataLoader, Subset

import common
from lib.core.trainer import Trainer
from lib.dataset.badminton import build_badminton_dataset
from lib.dataset.badminton_sequence import build_badminton_sequence_dataset
from lib.models.build import build_submodules
from lib.models.HeatFormer import HeatFormerEncoderDecoder
from lib.models.HeatFormer_temporal import (HeatFormerTemporal, load_heatformer_checkpoint,
                                            load_heatformer_state_dict)
from lib.models.smpl import SMPL_orig, SMPL_MODEL_DIR
from lib.utils.temporal_utils import fold_time
from lib.utils.utils import get_optimizer

T = 16          # B*T*V = 80 > 64, the batch_size SMPL_orig is created with
ATOL = 1e-5


def setUpModule():
    """One base model and one temporal model sharing the same frozen sub-modules and weights."""
    global cfg, cfg_off, base, temporal, target
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(0)

    # Compared with the official lib/models/HeatFormer.py, which aligns with the ground-truth root and
    # keeps the GCEstimator frozen; the 'pgt' / trainable-GCEstimator path is covered in test_sync_settings.py.
    official = {'MODEL.TEMPORAL.ALIGN': 'gt', 'MODEL.TEMPORAL.TRAIN_GCESTIMATOR': False,
                'DATASET.SPLIT.VAL_PER_RALLY': 0}
    cfg = common.get_cfg(**{'MODEL.TEMPORAL.SEQ_LEN': T}, **official)
    cfg_off = common.get_cfg(**{'MODEL.TEMPORAL.ENABLE': False}, **official)
    sub = build_submodules(cfg)
    base = HeatFormerEncoderDecoder(cfg=cfg_off, query_type=cfg.MODEL.QUERY_TYPE, **sub).to(cfg.DEVICE)
    temporal = HeatFormerTemporal(cfg=cfg, query_type=cfg.MODEL.QUERY_TYPE, **sub).to(cfg.DEVICE)
    if common.HAS_CKPT:
        state = torch.load(os.environ['HEATFORMER_CKPT'], map_location='cpu')['model']
        base.load_state_dict(state, strict=True)
        del state
    load_heatformer_state_dict(temporal, base.state_dict())
    base.eval()
    temporal.eval()

    ds = build_badminton_sequence_dataset(cfg, 'val')
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)))
    target, _ = fold_time(common.to_device(batch))
    print(f'\n[{"real" if common.HAS_DATA else "FAKE"} data, '
          f'{"checkpoint" if common.HAS_CKPT else "RANDOM"} weights, {cfg.DEVICE}]')


@torch.no_grad()
def run(model, **kw):
    return model(common.clone(target), **kw)   # forward() writes into target['joints_vis']


def take(x, a, b):
    return {k: take(v, a, b) for k, v in x.items()} if isinstance(x, dict) else x[a:b]


@torch.no_grad()
def run_base(frames_per_call=2):
    """Original model on all T frames. It treats frames independently (eval mode), and its fuser
    does not fit T frames in GPU memory at once, so it is called on a few frames at a time."""
    outs = [base(common.clone(take(target, a, a + frames_per_call))) for a in range(0, T, frames_per_call)]
    return [{k: torch.cat([o[i][k] for o in outs]) for k in outs[0][i] if outs[0][i][k].dim() > 0}
            for i in range(len(outs[0]))]


class IdentityTest(unittest.TestCase):
    def test_same_output_as_original_at_init(self):
        ref = run_base()
        out = run(temporal, seq_len=T)
        self.assertEqual(len(ref), cfg.MODEL.ITERS)
        self.assertEqual(len(out), cfg.MODEL.ITERS)
        self.assertEqual(ref[0]['pose'].shape[0], T * len(cfg.DATASET.USE_VIEWS))
        for i, (r, o) in enumerate(zip(ref, out)):
            for k in ('pose', 'betas', 'cam', 'verts', 'regress_joints'):
                self.assertTrue(torch.isfinite(r[k]).all(), f'iter {i} {k}')
                diff = float((r[k] - o[k]).abs().max())
                print(f'  iter {i + 1} {k:15s} max |diff| = {diff:.2e}')
                self.assertTrue(torch.allclose(r[k], o[k], atol=ATOL), f'iter {i} {k}: {diff}')

    def test_same_output_with_identical_batching(self):
        """Both models called on the same 2 frames (temporal active with T=2): no batching
        difference is left, so the comparison is absolute (rtol=0)."""
        worst = 0.0
        for a in range(0, T, 2):
            part = take(target, a, a + 2)
            with torch.no_grad():
                ref = base(common.clone(part))
                out = temporal(common.clone(part), seq_len=2)
            for r, o in zip(ref, out):
                for k in ('pose', 'betas', 'cam', 'verts', 'regress_joints'):
                    worst = max(worst, float((r[k] - o[k]).abs().max()))
                    self.assertTrue(torch.allclose(r[k], o[k], atol=ATOL, rtol=0), k)
        print(f'  same batching: max |diff| over all iterations and outputs = {worst:.2e}')

    def test_output_changes_once_temporal_weights_are_nonzero(self):
        """Guards the identity test: the temporal layer really is on the path to pose and betas."""
        saved = temporal.temporal.proj_out.weight.detach().clone()
        try:
            torch.nn.init.normal_(temporal.temporal.proj_out.weight, std=0.02)
            ref, out = run_base(), run(temporal, seq_len=T)
            self.assertFalse(torch.allclose(ref[0]['pose'], out[0]['pose'], atol=ATOL))
            self.assertFalse(torch.allclose(ref[0]['betas'], out[0]['betas'], atol=ATOL))
            # seq_len=1 switches it off again
            out1 = run(temporal, seq_len=1)
            self.assertTrue(torch.allclose(ref[-1]['pose'], out1[-1]['pose'], atol=ATOL))
        finally:
            temporal.temporal.proj_out.weight.data.copy_(saved)


class CheckpointTest(unittest.TestCase):
    def temporal_keys(self):
        return {k for k in temporal.state_dict() if k.startswith('temporal.')}

    def test_missing_keys_are_exactly_the_temporal_ones(self):
        missing = load_heatformer_state_dict(temporal, base.state_dict())
        self.assertEqual(set(missing), self.temporal_keys())
        self.assertGreater(len(missing), 0)

    def test_incomplete_or_foreign_weights_are_rejected(self):
        state = dict(base.state_dict())
        state.pop('decpose_smpl.weight')
        with self.assertRaises(AssertionError):
            load_heatformer_state_dict(temporal, state)
        state = dict(base.state_dict())
        state['not_a_heatformer_weight'] = torch.zeros(1)
        with self.assertRaises(AssertionError):
            load_heatformer_state_dict(temporal, state)

    @unittest.skipUnless(common.HAS_CKPT, 'HEATFORMER_CKPT not set')
    def test_real_checkpoint_file(self):
        missing = load_heatformer_checkpoint(temporal, os.environ['HEATFORMER_CKPT'])
        self.assertEqual(set(missing), self.temporal_keys())


class SmplBatchTest(unittest.TestCase):
    def test_more_than_64_bodies(self):
        smpl = SMPL_orig(cfg.J_regressor, SMPL_MODEL_DIR, batch_size=64, create_transl=False)
        n = 80
        rot = torch.eye(3).expand(n, 24, 3, 3).clone()
        rot[:, 1:] += 0.01 * torch.randn(n, 23, 3, 3)
        betas = torch.randn(n, 10)
        full = smpl(global_orient=rot[:, :1], body_pose=rot[:, 1:], betas=betas, pose2rot=False)
        self.assertEqual(tuple(full['verts'].shape), (n, 6890, 3))
        self.assertEqual(tuple(full['regress_joints'].shape), (n, 17, 3))
        for s in (slice(0, 40), slice(40, 80)):
            part = smpl(global_orient=rot[s, :1], body_pose=rot[s, 1:], betas=betas[s], pose2rot=False)
            self.assertTrue(torch.allclose(full['verts'][s], part['verts'], atol=1e-5))


class TrainerTest(unittest.TestCase):
    """Two optimisation steps through lib/core/trainer.py, with and without the temporal module."""

    def two_steps(self, cfg_run, model, dataset):
        loader = DataLoader(Subset(dataset, [0, 1]), batch_size=cfg_run.TRAIN.BATCH_SIZE, num_workers=0)
        state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        opt = get_optimizer(model=model, optim_type=cfg_run.TRAIN.OPTIM, lr=cfg_run.TRAIN.LR, weight_decay=0.0)
        trainer = Trainer(cfg=cfg_run, train_loader=loader, valid_loader=loader, model=model, discriminator=None,
                          optimizer=opt, optimizer_disc=None, epoch=1, device=cfg_run.DEVICE, logdir='')
        try:
            trainer.train(0)
            trainer.validate(0)
            performance = trainer.evaluate()
            self.assertTrue(torch.isfinite(torch.as_tensor(performance)))
            changed = {k for k, v in model.state_dict().items() if not torch.equal(v.cpu(), state[k])}
        finally:
            model.load_state_dict(state)   # the two models share sub-modules: put everything back
            model.eval()
        return changed

    def test_original_model_still_trains(self):
        cfg_run = common.get_cfg(**{'MODEL.TEMPORAL.ENABLE': False, 'TRAIN.BATCH_SIZE': 2})
        ds = build_badminton_dataset(cfg_run, 'val')
        loader = DataLoader(Subset(ds, range(4)), batch_size=2, num_workers=0)
        state = {k: v.cpu().clone() for k, v in base.state_dict().items()}
        opt = get_optimizer(model=base, optim_type=cfg_run.TRAIN.OPTIM, lr=cfg_run.TRAIN.LR, weight_decay=0.0)
        trainer = Trainer(cfg=cfg_run, train_loader=loader, valid_loader=loader, model=base, discriminator=None,
                          optimizer=opt, optimizer_disc=None, epoch=1, device=cfg_run.DEVICE, logdir='')
        try:
            trainer.train(0)
            trainer.validate(0)
            self.assertTrue(torch.isfinite(torch.as_tensor(trainer.evaluate())))
            self.assertFalse(torch.equal(base.state_dict()['decpose_smpl.weight'].cpu(), state['decpose_smpl.weight']))
        finally:
            base.load_state_dict(state)
            base.eval()

    def test_temporal_model_trains(self):
        cfg_run = common.get_cfg(**{'MODEL.TEMPORAL.SEQ_LEN': 4})
        ds = build_badminton_sequence_dataset(cfg_run, 'val')
        changed = self.two_steps(cfg_run, temporal, ds)
        self.assertIn('temporal.proj_out.weight', changed)
        self.assertIn('temporal.attn.in_proj_weight', changed)   # gets gradient from the 2nd step on
        self.assertIn('decpose_smpl.weight', changed)


if __name__ == '__main__':
    unittest.main()
