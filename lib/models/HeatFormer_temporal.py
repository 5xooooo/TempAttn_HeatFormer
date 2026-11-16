import os

import torch
import torchvision.transforms.functional as F

from einops import rearrange

from lib.models.HeatFormer import HeatFormerEncoderDecoder
from lib.models.temporal import TemporalAttention
from lib.models.composer import batch_heatmap_generator_vis
from lib.utils.geometry import rot6d_to_rotmat, rot6d_to_rotmat_g


class HeatFormerTemporal(HeatFormerEncoderDecoder):
    """HeatFormer with temporal attention between the decoder and the SMPL update heads.

    forward() is a copy of HeatFormerEncoderDecoder.forward with three changes:
      1. xc = self.temporal(xc, seq_len) right before decpose_smpl / decshape_smpl,
         with one temporal module shared by all iterations;
      2. the number of views is read from the input instead of cfg.DATASET.NUM_VIEWS
         (the fuser's camera count is set from the input as well, see set_fuser_views, so a
         batch may have fewer cameras than cfg.DATASET.NUM_VIEWS: view dropout, --drop_view);
         the frozen modules stay in eval mode during training and are called on a few
         frames at a time (MODEL.TEMPORAL.FUSER_CHUNK / IMAGE_CHUNK) to bound peak memory;
      3. cfg.MODEL.TEMPORAL.ALIGN = 'pgt' places the SMPL estimate with the fuser's
         triangulated joints instead of target['c_3d'].
    The time axis is already folded into the batch: every tensor in target is (B*T, V, ...).
    calculate_loss is inherited unchanged.
    """

    def __init__(self, cfg, fuser, fuse_encoder, img_backbone, GCestimator, criterion, query_type=1):
        super().__init__(cfg, fuser, fuse_encoder, img_backbone, GCestimator, criterion, query_type)

        context_dim = self.decpose_smpl.in_features
        tcfg = cfg.MODEL.TEMPORAL
        # Our temporal attention definition
        self.temporal = TemporalAttention(
            dim=context_dim,
            hidden_dim=tcfg.DIM,
            heads=tcfg.HEADS,
            max_len=tcfg.MAX_LEN,
            enable=tcfg.ENABLE and tcfg.ATTENTION,
        )
        assert tcfg.ALIGN in ('gt', 'pgt'), f'unknown MODEL.TEMPORAL.ALIGN {tcfg.ALIGN}'
        self.align = tcfg.ALIGN
        self.fuser_chunk = tcfg.FUSER_CHUNK
        self.image_chunk = tcfg.IMAGE_CHUNK
        # Same switch as the earlier badminton fine-tune: the GCEstimator receives gradients.
        self.train_gcestimator = tcfg.TRAIN_GCESTIMATOR

    # Modules that never receive gradients. They are kept in eval mode so that their
    # BatchNorm statistics stay those of the checkpoint and their output for a frame
    # does not depend on which other frames are in the batch.
    FROZEN = ('fuser', 'img_backbone', 'GCEstimator')

    def frozen_modules(self):
        """Names of the sub-modules that are not trained."""
        names = [n for n in self.FROZEN if not (n == 'GCEstimator' and self.train_gcestimator)]
        if not self.fuse_encoder_train:
            names.append('fuse_encoder')
        return names

    def train(self, mode=True):
        super().train(mode)
        for name in self.frozen_modules():
            getattr(self, name).eval()
        return self

    def run_frozen(self, module, x):
        """module(x), self.image_chunk images at a time. Only for per-image modules that are
        frozen and in eval mode: the result equals one call on everything, with less peak memory."""
        chunk = self.image_chunk
        if chunk <= 0 or x.shape[0] <= chunk:
            return module(x)
        return torch.cat([module(x[i:i + chunk]) for i in range(0, x.shape[0], chunk)], dim=0)

    def encode_heatmap(self, heatmap):
        if self.fuse_encoder_train:
            return self.fuse_encoder(heatmap)
        return self.run_frozen(self.fuse_encoder, heatmap)

    def set_fuser_views(self, n_view):
        """Tell the fuser how many cameras the batch has.

        The fuser stores the camera count it was built with (cfg.DATASET.NUM_VIEWS) and uses it to
        split its (batch*view) rows; it has no weights that depend on it. View dropout and the
        missing-camera test feed fewer cameras, so the count is set from the input on every call.
        """
        assert n_view >= 2, 'the fuser triangulates: at least 2 cameras are needed'
        for m in self.fuser.modules():
            if hasattr(m, 'nview'):
                m.nview = n_view

    def run_fuser(self, target):
        """self.fuser(target), a few frames at a time.

        The epipolar fusion inside the fuser allocates about 3.5 GB per frame (5 views), so a
        whole sequence does not fit in one call. The fuser is frozen and in eval mode, hence
        the result is the same as one call on the full batch.
        """
        self.set_fuser_views(target['inp'].shape[1])
        n = target['inp'].shape[0]
        chunk = self.fuser_chunk
        if chunk <= 0 or n <= chunk:
            return self.fuser(target)

        starts = list(range(0, n, chunk))
        if n - starts[-1] == 1:   # the fuser cannot take a single frame (.squeeze() on the batch axis)
            starts.pop()
        bounds = list(zip(starts, starts[1:] + [n]))

        def take(x, a, b):
            if isinstance(x, dict):
                return {k: v if k == 'meta' else take(v, a, b) for k, v in x.items()}
            return x[a:b] if torch.is_tensor(x) else x

        outs = [self.fuser(take(target, a, b)) for a, b in bounds]
        return {k: torch.cat([o[k] for o in outs], dim=0) for k in outs[0] if torch.is_tensor(outs[0][k])}

    def forward(self, target, eval=False, epoch=0, seq_len=None):
        with torch.no_grad():

            batch_size, n_view = target['inp'].shape[:2]   # batch_size = B * T

            # heatmap fusion
            out_dict = self.run_fuser(target)  # j2d for original image
            if self.cfg.MODEL.FUSE_TYPE == 'NO':
                j2d = out_dict['j2d_NoFuse']
                pgt = out_dict.get('j3d_NoFuse')
            elif self.cfg.MODEL.FUSE_TYPE == 'SCORE':
                j2d = out_dict['j2d_ScoreFuse']
                pgt = out_dict.get('j3d_ScoreFuse')

            # joints (camera coords) whose root places the SMPL estimate in each view
            if self.align == 'pgt':
                assert pgt is not None, \
                    "MODEL.TEMPORAL.ALIGN='pgt' needs a fuser that triangulates (lib/models/adafuse_for_eval_mm.py)"
                ref_3d = pgt
            else:
                ref_3d = target['c_3d']

            j2d_pred = rearrange(j2d, 'b v c j -> b v j c')

            j2d_pred_crop = torch.einsum('bvij,bvkj->bvki', target['trans_ad'], j2d_pred)

            heatmap_96x96, target['joints_vis'] = batch_heatmap_generator_vis(
                j2d_pred_crop,
                target['joints_vis'],
                self.cfg.DATASET.HEATMAP_SIZE,
                self.cfg.DATASET.AD_IMG_SIZE,
                self.cfg.DATASET.sigma
                )

            heatmap_96x96 = rearrange(heatmap_96x96, "b v j h w -> (b v) j h w")
            inp_size = self.cfg.MODEL.VIT.HM_SIZE
            heatmap = F.resize(img=heatmap_96x96, size=(inp_size, inp_size))[..., 32:-32]

            # image feature
            vit_inp = rearrange(target['ad_inp'], 'b v c h w -> (b v) c h w')
            img_feat = self.run_frozen(self.img_backbone, vit_inp[..., 32:-32])    # (batch * n_view 1280 16 12)

        # HeatEncoder
        with torch.set_grad_enabled(self.fuse_encoder_train):
            hm_feat = self.encode_heatmap(heatmap)                # (batch * n_view 1024 16 12)

        # Estimate global orient
        with torch.set_grad_enabled(self.train_gcestimator and torch.is_grad_enabled()):
            delta_global_orient, delta_cam = self.GCEstimator(img_feat)

        # Start Neural Optimization
        ret = []
        if eval:
            hm_ret = []
            hm_ret.append(heatmap)
        for iter in range(self.cfg.MODEL.ITERS + 1):
            if iter>0:
                with torch.set_grad_enabled(self.fuse_encoder_train):
                    hm_smpl_feat = self.encode_heatmap(heatmap_smpl)

                if self.cfg.MODEL.WITH_IMG:
                    kv_x = torch.cat([img_feat, hm_feat], dim=-3) # (batch * n_view C h w)
                    q_x = torch.cat([img_feat, hm_smpl_feat], dim=-3)
                else:
                    kv_x = hm_feat
                    q_x = hm_smpl_feat

                # Type 1 query : Avgpooled after concatenating image features and heatmap features
                if self.query_type == 1:
                    kv_x = rearrange(kv_x, '(b v) c h w -> b v c h w', v=n_view)
                    q_x = rearrange(q_x, '(b v) c h w -> b v c h w', v=n_view)

                    kv_x = kv_x + self.pos_embed(kv_x)
                    q_x = q_x + self.pos_embed(q_x)

                    q_x = rearrange(q_x, 'b v c h w -> (b v) c h w')
                    q_x = self.avgpool_smpl(q_x)

                    # (batch * n_view 1024) => (batch n_view(token) 1024)
                    kv_x_batch = rearrange(kv_x, 'b v c h w -> b (v h w) c', v=n_view)
                    q_x_batch = rearrange(q_x, '(b v) c h w -> b (v h w) c', v=n_view)

                    query_out = self.Decoder(q_x_batch, context=kv_x_batch)

                    xc = query_out

                # Type 2 query : input to transformer decoder view by view
                elif self.query_type == 2:
                    kv_x = rearrange(kv_x, '(b v) c h w -> b v c h w', v=n_view)

                    kv_x = kv_x + self.pos_embed(kv_x)  # (batch view c h w)
                    q_x = q_x + self.pos_embed_2d(q_x)  # (batch * view c h w)

                    kv_x_batch = rearrange(kv_x, 'b v c h w -> b (v h w) c')
                    q_x_batch = rearrange(q_x, '(b v) c h w -> b v (h w) c', v=n_view)

                    query_out = torch.zeros_like(q_x_batch).float()
                    for v in range(n_view):
                        query_out [:, v:v+1] = self.Decoder(q_x_batch[:, v], context=kv_x_batch).unsqueeze(1)

                    query_out = rearrange(query_out, 'b v (h w) c -> (b v) c h w', h=16)
                    xc = rearrange(self.avgpool_smpl(query_out).flatten(1), '(b v) c -> b v c',  b=batch_size)

                # Type 3 query : input to transformer decoder after concatenating image features and heatmap features
                elif self.query_type == 3:
                    kv_x = rearrange(kv_x, '(b v) c h w -> b v c h w', v=n_view)
                    q_x = rearrange(q_x, '(b v) c h w -> b v c h w', v=n_view)

                    kv_x = kv_x + self.pos_embed(kv_x)  # (batch view c h w)
                    q_x = q_x + self.pos_embed(q_x)  # (batch view c h w)

                    kv_x_batch = rearrange(kv_x, 'b v c h w -> b (v h w) c')
                    q_x_batch = rearrange(q_x, 'b v c h w -> b (v h w) c')

                    query_out = self.Decoder(q_x_batch, context=kv_x_batch)
                    query_out = rearrange(query_out, 'b (v h w) c -> (b v) c h w', v=n_view, h=16)
                    xc = rearrange(self.avgpool_smpl(query_out).flatten(1), '(b v) c -> b v c',  b=batch_size)

                # ---- temporal attention: xc is (B*T, V, C), mixed along T for each view ----
                xc = self.temporal(xc, seq_len)

                global_orient = rearrange(pose, '(b v) p -> b v p', b=batch_size)[:, :, :6]
                body_pose = rearrange(pose, '(b v) p -> b v p', b=batch_size)[:, :, 6:]
                betas_bv = rearrange(betas, '(b v) p -> b v p', b=batch_size)
                cam_bv = rearrange(cam, '(b v) p -> b v p', b=batch_size)

                body_pose = body_pose + self.decpose_smpl(xc)
                betas_bv = betas_bv + self.decshape_smpl(xc)

                preds = {
                    'pose' : rearrange(torch.cat([global_orient, body_pose], dim=-1), 'b v p->(b v) p'),
                    'betas' : rearrange(betas_bv, 'b v n->(b v) n'),
                    'cam' : rearrange(cam_bv, 'b v p -> (b v) p')
                }

                # rot6d => rotmat
                global_orient_mat = rot6d_to_rotmat_g(preds['pose'][:, :6]).reshape(-1, 1, 3, 3)
                body_pose_mat = rot6d_to_rotmat(preds['pose'][:, 6:]).reshape(-1, 23, 3, 3)
                pose_mat = torch.cat([global_orient_mat, body_pose_mat], dim=1)

                preds['pose_mat'] = pose_mat

                smpl_out = self.smpl(
                    global_orient=pose_mat[:, :1],
                    body_pose=pose_mat[:, 1:],
                    betas=preds['betas'].reshape(-1, 10),
                    pose2rot=False
                )

                for key in smpl_out:
                    preds[key] = smpl_out[key]

                # update
                pose = preds['pose']
                betas = preds['betas']
                cam = preds['cam']

                ref_3d_flat = rearrange(ref_3d, 'b v j c -> (b v) j c')
                pred_3d = preds['regress_joints']

                # align for heatmap generation
                transl = ref_3d_flat[:, 0] - pred_3d[:, 0]
                regress_3d = pred_3d + transl.unsqueeze(1)

                # translation that puts the root-relative SMPL output at the reference root (camera coords)
                preds['transl'] = transl
                if self.align == 'pgt':
                    preds['pgt'] = pgt

                ret.append(preds)

            if iter == 0:
                heatmap_cur_smpl, pose, betas, cam, smpl_init = self.smpl.make_init_heatmap(
                    K=target['camera_param']['K'],
                    joints_3d_cam=ref_3d,
                    heatmap_size=self.cfg.DATASET.HEATMAP_SIZE,
                    image_size=self.cfg.DATASET.AD_IMG_SIZE,
                    sigma=self.cfg.DATASET.sigma,
                    trans=target['trans_ad'],
                    delta_global_orient=delta_global_orient,
                    delta_cam=delta_cam,
                    eval=eval,
                    g_rot=True
                )
                if eval and self.align == 'pgt':
                    smpl_init['pgt'] = pgt
            else:
                heatmap_cur_smpl = self.smpl.make_heatmap(
                    K=target['camera_param']['K'],
                    regress_joints=regress_3d,
                    heatmap_size=self.cfg.DATASET.HEATMAP_SIZE,
                    image_size=self.cfg.DATASET.AD_IMG_SIZE,
                    sigma=self.cfg.DATASET.sigma,
                    trans=target['trans_ad'],
                )

            # Joints Heatmap calculated from current smpl estimation (batch * n_view n_joints heat_h heat_w)
            heatmap_cur_smpl = rearrange(heatmap_cur_smpl, 'b v j h w -> (b v) j h w')

            inp_size = self.cfg.MODEL.VIT.HM_SIZE
            heatmap_smpl = F.resize(img=heatmap_cur_smpl, size=(inp_size, inp_size))[..., 32:-32]

            # Calculate Heatmap loss
            if iter>0 and self.cfg.LOSS.HEATMAP:
                preds['loss_heatmap'] = self.cfg.LOSS.HEATMAP[iter-1] * self.criterion[7](heatmap_96x96, heatmap_cur_smpl)

            if eval:
                hm_ret.append(heatmap_smpl)

        if not eval:
            return ret
        else:
            return ret, hm_ret, smpl_init


def resolve_checkpoint_path(cfg):
    """cfg.MODEL.PRETRAINED, or the environment variable HEATFORMER_CKPT when that is empty ('' if neither is set)."""
    return cfg.MODEL.PRETRAINED or os.environ.get('HEATFORMER_CKPT', '')


def load_heatformer_state_dict(model, state_dict):
    """Load original HeatFormer weights into a HeatFormerTemporal model.

    Every weight given must be used, and the only weights that may be absent are those of
    the temporal module. Returns the list of missing (= temporal) keys.
    """
    result = model.load_state_dict(state_dict, strict=False)
    missing, unexpected = list(result.missing_keys), list(result.unexpected_keys)

    assert not unexpected, f'unexpected keys in checkpoint: {unexpected[:10]}'
    not_temporal = [k for k in missing if not k.startswith('temporal.')]
    assert not not_temporal, f'checkpoint lacks non-temporal weights: {not_temporal[:10]}'

    return missing


def load_heatformer_checkpoint(model, path, map_location='cpu'):
    """Read checkpoint['model'] from an original HeatFormer checkpoint file and load it with
    load_heatformer_state_dict (missing keys: temporal only; unexpected keys: none)."""
    checkpoint = torch.load(path, map_location=map_location)
    return load_heatformer_state_dict(model, checkpoint['model'])
