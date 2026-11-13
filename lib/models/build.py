import torch

from lib.core.loss import get_loss
from lib.models.smpl import get_smpl_faces
from lib.models.GCEstimator import GCEstimator
from lib.models.backbone.vit import get_vit
from lib.models.FuseEncoder import FuseEncoder
from lib.models.backbone.pose_resnet_j33 import get_pose_net
from lib.models.HeatFormer import HeatFormerEncoderDecoder
from lib.models.HeatFormer_temporal import (HeatFormerTemporal, load_heatformer_checkpoint,
                                            resolve_checkpoint_path)


def build_submodules(cfg):
    """The frozen parts and the loss, built the same way as train.py / eval.py (no weights loaded)."""
    if cfg.MODEL.TEMPORAL.ALIGN == 'pgt':
        from lib.models.adafuse_for_eval_mm import get_multiview_pose_net   # also triangulates (metres)
    else:
        from lib.models.adafuse import get_multiview_pose_net
    heatmapper = get_pose_net(cfg).to(cfg.DEVICE)
    return dict(
        fuser=get_multiview_pose_net(heatmapper, cfg).to(cfg.DEVICE),
        fuse_encoder=FuseEncoder(cfg).to(cfg.DEVICE),
        img_backbone=get_vit(cfg).to(cfg.DEVICE),
        GCestimator=GCEstimator().to(cfg.DEVICE),
        criterion=get_loss(cfg.TRAIN.BATCH_SIZE, get_smpl_faces()),
    )


def build_heatformer(cfg, load_pretrained=True, submodules=None):
    """HeatFormerTemporal if cfg.MODEL.TEMPORAL.ENABLE, else the original HeatFormerEncoderDecoder.

    load_pretrained: load the full HeatFormer checkpoint named by cfg.MODEL.PRETRAINED or the
    environment variable HEATFORMER_CKPT. If neither is set the model stays randomly initialised.
    """
    tcfg = cfg.MODEL.TEMPORAL
    assert tcfg.ENABLE or (tcfg.ALIGN == 'gt' and not tcfg.TRAIN_GCESTIMATOR), \
        "MODEL.TEMPORAL.ALIGN 'pgt' and TRAIN_GCESTIMATOR need MODEL.TEMPORAL.ENABLE: True " \
        "(set ATTENTION: False to run without the attention layer)"
    submodules = submodules or build_submodules(cfg)
    cls = HeatFormerTemporal if cfg.MODEL.TEMPORAL.ENABLE else HeatFormerEncoderDecoder
    model = cls(cfg=cfg, query_type=cfg.MODEL.QUERY_TYPE, **submodules).to(cfg.DEVICE)

    path = resolve_checkpoint_path(cfg) if load_pretrained else ''
    if path:
        if cfg.MODEL.TEMPORAL.ENABLE:
            missing = load_heatformer_checkpoint(model, path)
            print(f'Loaded {path}; {len(missing)} temporal tensors keep their initial values', flush=True)
        else:
            model.load_state_dict(torch.load(path, map_location='cpu')['model'], strict=True)
            print(f'Loaded {path}', flush=True)
    elif load_pretrained:
        print('No checkpoint given (MODEL.PRETRAINED / HEATFORMER_CKPT): random initialisation', flush=True)
    return model
