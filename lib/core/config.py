# -*- coding: utf-8 -*-

# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is
# holder of all proprietary rights on this computer program.
# You can only use this computer program if you have closed
# a license agreement with MPG or you get the right to use the computer
# program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and
# liable to prosecution.
#
# Copyright©2019 Max-Planck-Gesellschaft zur Förderung
# der Wissenschaften e.V. (MPG). acting on behalf of its Max Planck Institute
# for Intelligent Systems. All rights reserved.
#
# Contact: ps-license@tuebingen.mpg.de

import os
import os.path as osp
import argparse
from yacs.config import CfgNode as CN

# CONSTANTS
cur_dir = os.getcwd()
# The two environment variables below are optional overrides; without them the
# paths are exactly the ones used by the official code.
ROOT_DIR = os.environ.get('HEATFORMER_ROOT_DIR', osp.join(cur_dir, 'HeatFormer'))
BASE_DATA_DIR = os.environ.get('HEATFORMER_BASE_DATA_DIR', osp.join(cur_dir, 'HeatFormer/data/base_data'))
DB_DIR = osp.join(cur_dir, 'HeatFormer/data/preprocessed_data')
IMG_DIR = osp.join(cur_dir, 'HeatFormer/data/dataset')
MPII3D_DIR = osp.join(ROOT_DIR, 'mpi_inf_3dhp')
RICH_PATH = osp.join(cur_dir, 'RICH')
JOINT_REGRESSOR_TRAIN_EXTRA = osp.join(BASE_DATA_DIR, 'J_regressor_extra.npy')
SMPL_MEAN_PARAMS = osp.join(BASE_DATA_DIR, 'smpl_mean_params.npz')
SMPL_MODEL_DIR = BASE_DATA_DIR

H36M_kinematics = [[0, 1], [1, 2], [2, 3],
                   [0, 4], [4, 5], [5, 6],
                   [0, 7], [7, 8], [8, 9], [9, 10],
                   [8, 14], [14, 15], [15, 16],
                   [8, 11], [11, 12], [12, 13]]

# Configuration variables
cfg = CN()
cfg.EPOCH = 30
cfg.DEBUG = True
cfg.DEBUG_ITER = 5
cfg.DEVICE = 'cuda'
cfg.SEED_VALUE = 1
cfg.NUM_WORKERS = 16
cfg.LOGDIR = ''
cfg.DRY_RUN = True
cfg.FOCAL_LENGTH = 5000
cfg.CUDNN = CN()
cfg.CUDNN.BENCHMARK = True
cfg.CUDNN.DETERMINISTIC = False
cfg.CUDNN.ENABLED = True
cfg.J_regressor = 'J_regressor_h36m.npy'

cfg.DATASET = CN()
cfg.DATASET.NUM_JOINTS = 17
cfg.DATASET.NUM_VIEWS = 4
cfg.DATASET.USE_VIEW_H36M = [1, 2, 3, 4]
cfg.DATASET.USE_VIEW_MPII3D = [0, 2, 7, 8]
cfg.DATASET.SCALE_FACTOR = 0.3
cfg.DATASET.ROT_FACTOR = 40
cfg.DATASET.sigma = 3
cfg.DATASET.AD_IMG_SIZE = 0
cfg.DATASET.TRAIN_SAMPLING_H36M = 10
cfg.DATASET.TRAIN_SAMPLING_MPII3D = 10
cfg.DATASET.VALID_SAMPLING = 10

cfg.DATASET.IMG_SIZE = 384
cfg.DATASET.HEATMAP_SIZE = 96
cfg.DATASET.FLIP = True

# ---- badminton multi-view data (lib/dataset/badminton.py) ----
# Camera ids used for every sample, in this order.
cfg.DATASET.USE_VIEWS = [0, 2, 4, 7, 9]
# Several camera groups, one per player, e.g. [[0, 2, 4, 7, 9], [1, 3, 5, 6, 8]]: a crop file is read with
# the first group whose cameras it all contains. Empty -> the single group USE_VIEWS.
# Every group must have NUM_VIEWS cameras.
cfg.DATASET.VIEW_GROUPS = []
# Random scaling / shifting of the person box for training samples (fractions of the box size); 0 = off.
cfg.DATASET.JITTER_SCALE = 0.0
cfg.DATASET.JITTER_SHIFT = 0.0
# Directory with the per-rally crop files (<match>/<rally>_<player>.npz + .pack).
# Empty -> environment variable BADMINTON_CROPS_ROOT.
cfg.DATASET.BADMINTON_ROOT = ''
# True -> random tensors with the real shapes instead of reading BADMINTON_ROOT.
cfg.DATASET.BADMINTON_FAKE = False
# Split by match id. TRAIN empty = every match that is not in VAL or TEST.
cfg.DATASET.SPLIT = CN()
cfg.DATASET.SPLIT.TRAIN = []
cfg.DATASET.SPLIT.VAL = []
cfg.DATASET.SPLIT.TEST = []
# Text file (one 'match/rally' per line, path relative to the repo) with rallies of the TRAIN matches
# that form the val split instead of whole matches; they are removed from the train split. Empty = use VAL.
cfg.DATASET.SPLIT.VAL_RALLIES = ''
# Val samples kept per rally and player, spread evenly over the rally; 0 = all.
cfg.DATASET.SPLIT.VAL_PER_RALLY = 0

cfg.LOSS = CN()
cfg.LOSS.CUMSUM = False
cfg.LOSS.KP_2D = 0.0
cfg.LOSS.KP_3D = 300.0
cfg.LOSS.GLOBAL_ORIENT = 60.0
cfg.LOSS.POSE = 60.0
cfg.LOSS.BETA = 0.06
cfg.LOSS.ADVERSARIAL = 0.0 # 0.06
cfg.LOSS.VERTS = 0.0
cfg.LOSS.NORMAL_VECTOR = 0.0
cfg.LOSS.VERTS_ALL = False
cfg.LOSS.NORMAL_VECTOR_ALL = False
cfg.LOSS.HEATMAP = []
# Temporal smoothness (train_badminton.py, sequence batches only, T >= 3): weight of the L1 distance
# between predicted and ground-truth acceleration (second difference over consecutive frames) of the
# root-relative 3D joints, final iteration, every view. 0 = off.
cfg.LOSS.SMOOTH = 0.0

cfg.TRAIN = CN()
cfg.TRAIN.BATCH_SIZE = 16
cfg.TRAIN.DATASETS = ['h36m', 'mpii3d']
cfg.TRAIN.EVAL_DATASETS = 'h36m'
cfg.TRAIN.LR_STEP = [20, 30, 40]
cfg.TRAIN.LR_FACTOR = 0.2
# ---- step-based training (train_badminton.py) ----
cfg.TRAIN.MAX_STEPS = 20000
cfg.TRAIN.VAL_EVERY = 1000
cfg.TRAIN.LR_STEPS = []   # steps at which the learning rate is multiplied by LR_FACTOR
cfg.TRAIN.OPTIM = 'Adam'
cfg.TRAIN.LR = 0.00001
cfg.TRAIN.WD = 0.0
cfg.TRAIN.TEMPORAL_LR_MULT = 1.0   # learning rate of the temporal attention layer = LR x this
cfg.TRAIN.DISC_LR = 0.00001
cfg.TRAIN.DISC_WD = 0.0
# View dropout (train_badminton.py, training batches only): with probability PROB a batch loses NUM
# randomly chosen cameras, the same ones for every frame of the batch (for a sequence: the whole window).
# The cameras are removed before the frozen fuser, so they reach neither the triangulation, the
# decoder nor the loss. Requires HeatFormerTemporal (MODEL.TEMPORAL.ENABLE). 0 = off.
cfg.TRAIN.VIEW_DROPOUT = CN()
cfg.TRAIN.VIEW_DROPOUT.PROB = 0.0
cfg.TRAIN.VIEW_DROPOUT.NUM = 1

cfg.MODEL = CN()
cfg.MODEL.TYPE = 'transformer_decoder_token'
cfg.MODEL.SMPL_HEAD_DIM = 1024
cfg.MODEL.ITERS = 3
cfg.MODEL.ADAFUSE = CN()
cfg.MODEL.ADAFUSE.PRETRAINED = ''
cfg.MODEL.HEATMAP_BACKBONE = CN()
cfg.MODEL.HEATMAP_BACKBONE.PRETRAINED = ''
cfg.MODEL.HEATMAP_BACKBONE.SIZE = 224
cfg.MODEL.VIT = CN()
cfg.MODEL.VIT.IMG_PRETRAINED = ''
cfg.MODEL.VIT.HM_PRETRAINED = ''
cfg.MODEL.VIT.HM_SIZE = 256
cfg.MODEL.HEATMAP = 'epipolar'
cfg.MODEL.BACKBONE_FREEZE = True
cfg.MODEL.FUSE_TYPE = 'NO'
cfg.MODEL.QUERY_TYPE = 1
cfg.MODEL.ALL_EST = False
cfg.MODEL.DIFF_V = True
cfg.MODEL.DIFF_ONLY = False
cfg.MODEL.PRETRAINED = ''  # full HeatFormer checkpoint; empty -> environment variable HEATFORMER_CKPT
cfg.MODEL.WITH_IMG = True

# ---- temporal attention (lib/models/temporal.py), off by default ----
cfg.MODEL.TEMPORAL = CN()
cfg.MODEL.TEMPORAL.ENABLE = False
# False keeps HeatFormerTemporal and its data pipeline but skips the attention layer (control runs).
cfg.MODEL.TEMPORAL.ATTENTION = True
# True: the GCEstimator (global orientation) is trained too. Only HeatFormerTemporal supports it.
cfg.MODEL.TEMPORAL.TRAIN_GCESTIMATOR = False
cfg.MODEL.TEMPORAL.SEQ_LEN = 16        # frames per window (T)
cfg.MODEL.TEMPORAL.WINDOW_STRIDE = 8   # step between window starts, in frames of the rally
# Video frames between consecutive frames of a window; 0 = the stride of the crops. Set it to the
# training stride (5) when running a temporal model on denser crops (e.g. stride-1 test crops).
cfg.MODEL.TEMPORAL.FRAME_GAP = 0
cfg.MODEL.TEMPORAL.DIM = 512           # width of the temporal attention layer
cfg.MODEL.TEMPORAL.HEADS = 8
cfg.MODEL.TEMPORAL.MAX_LEN = 64        # longest T the positional encoding supports
# Root position used to place the current SMPL estimate when drawing its heatmap:
# 'gt' = target['c_3d'] (same as lib/models/HeatFormer.py),
# 'pgt' = triangulated joints from the fuser (same as lib/models/HeatFormer_pseudo_gt.py).
cfg.MODEL.TEMPORAL.ALIGN = 'gt'
# Frames per call of the (frozen) fuser; its epipolar fusion needs ~3.5 GB per frame. 0 = all at once.
cfg.MODEL.TEMPORAL.FUSER_CHUNK = 2
# Images (frames x views) per call of the other frozen per-image modules (image ViT, HeatEncoder). 0 = all at once.
cfg.MODEL.TEMPORAL.IMAGE_CHUNK = 20

cfg.MODEL.ENCODER = CN()
cfg.MODEL.ENCODER.DIM = 2048
cfg.MODEL.ENCODER.TOKEN_DIM = 512
cfg.MODEL.ENCODER.DEPTH = 6
cfg.MODEL.ENCODER.HEADS = 8

cfg.MODEL.DECODER = CN()
cfg.MODEL.DECODER.DIM = 2048
cfg.MODEL.DECODER.TOKEN_DIM = 512
cfg.MODEL.DECODER.DEPTH = 6
cfg.MODEL.DECODER.HEADS = 8

cfg.POSE_RESNET = CN()
cfg.POSE_RESNET.PRETRAINED = ''
cfg.POSE_RESNET.FINAL_CONV_KERNEL = 1
cfg.POSE_RESNET.DECONV_WITH_BIAS = False
cfg.POSE_RESNET.NUM_DECONV_LAYERS = 3
cfg.POSE_RESNET.NUM_DECONV_FILTERS = [256, 256, 256]
cfg.POSE_RESNET.NUM_DECONV_KERNELS = [4, 4, 4]
cfg.POSE_RESNET.NUM_LAYERS = 152

cfg.CAM_FUSION = CN()
cfg.CAM_FUSION.CROSSVIEW_FUSION = True

def get_cfg_defaults():
    """Get a yacs CfgNode object with default values for my_project."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    return cfg.clone()


def update_cfg(cfg_file):
    cfg = get_cfg_defaults()
    cfg.merge_from_file(cfg_file)
    return cfg.clone()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='./configs/config.yaml', help='cfg file path')
    parser.add_argument('--gpu', type=str, default='1', help='gpu num')

    args = parser.parse_args()
    print(args, end='\n\n')
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['EGL_DEVICE_ID'] = str(args.gpu)

    cfg_file = osp.join(ROOT_DIR, args.cfg)
    if args.cfg is not None:
        cfg = update_cfg(osp.join(ROOT_DIR, args.cfg))
    else:
        cfg = get_cfg_defaults()    

    return cfg, cfg_file, args

def parse_args_eval():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='./configs/config.yaml', help='cfg file path')
    parser.add_argument('--pretrain', type=str, default='lib/models/pretrain/model_best_iter3.pth.tar', help='pretrain model path')
    parser.add_argument('--align_type', type=str, default='pgt', help='How to estimate the translation. Select from ["gt", "pgt", "est"]')
    parser.add_argument('--dataset', type=str, default='H36M', help='Select from ["H36M", "MPII3D"]')
    parser.add_argument('--output_all', type=bool, default=True, help='output results after each iteration (afetr 1, 2, and 3)')
    parser.add_argument('--score', type=float, default=0.3, help='use joints for evaluation whose confidence is higher than argument')
    parser.add_argument('--save', type=bool, default=True, help='save rendering results')
    parser.add_argument('--save_freq', type=int, default=200, help='save frequent')
    parser.add_argument('--save_dir', type=str, default='VAL_RES')
    parser.add_argument('--gpu', type=str, default='0', help='gpu num')

    args = parser.parse_args()
    print(args, end='\n\n')
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['EGL_DEVICE_ID'] = str(args.gpu)

    cfg_file = osp.join(ROOT_DIR, args.cfg)
    if args.cfg is not None:
        cfg = update_cfg(osp.join(ROOT_DIR, args.cfg))
    else:
        cfg = get_cfg_defaults()    

    return cfg, cfg_file, args
