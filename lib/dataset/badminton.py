"""
Per-frame badminton dataset: one sample = one frame of one player seen from V cameras.

Reads the crop files written by the badminton preprocessing (one pair per rally and player):
    <root>/<match>/<rally>_<player>.npz    ground truth + crop index
    <root>/<match>/<rally>_<player>.pack   JPEG crops, concatenated
npz fields (N = frames kept for this rally, C = cameras stored in the file):
    frames (N,)  frame number in the rally video     cams (C,)  camera ids
    offsets, lengths (N,C)  byte range of each JPEG in the .pack
    crop_xy0 (N,C,2)  top-left corner of the crop in the full image
    bbox (N,C,4)      person box x0,y0,x1,y1 in the full image
    inside (N,C)      fraction of the 17 joints inside the image
    body_pose (N,72)  SMPL axis-angle (world), beta (10,), trans (N,3)   -- neutral SMPL
    R (C,3,3), t (C,3), K (C,3,3)   world -> camera, metres
    match, rally, player, stride (frame step used when the crops were built)

Output (target dict expected by HeatFormer), V = len(use_views):
    inp (V,3,384,384)  ad_inp (V,3,256,256)  trans_ad (V,2,3)  aug_trans (V,3,3)
    camera_param {R (V,3,3), t (V,3), K (V,3,3)}  joints_vis (V,17)
    c_3d (V,17,3)  c_2d_trans (V,17,2)  pose_c (V,72)  shape_c (V,10)  verts (V,6890,3)

FakeBadmintonDataset returns random tensors with the same keys and shapes, for running
the code without the data.
"""
import os
import os.path as osp
from glob import glob

import cv2
import numpy as np
import smplx
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from lib.core.config import BASE_DATA_DIR
from lib.utils.transform import get_affine_transform

MARGIN = 1.2   # the person box is enlarged by this factor before cropping


def expand_to_aspect_ratio(cur_scale, target=(192, 256)):
    """Same as lib/dataset/multiview_BEHAVE.py."""
    w, h = cur_scale[0] * 200, cur_scale[1] * 200
    w_t, h_t = target
    if h * w_t < h_t * w:
        return np.array([w, max(h_t * w / w_t, h)])
    return np.array([max(w_t * h / h_t, w), h])


def resolve_badminton_root(cfg):
    """cfg.DATASET.BADMINTON_ROOT, or the environment variable BADMINTON_CROPS_ROOT when that is empty."""
    return cfg.DATASET.BADMINTON_ROOT or os.environ.get('BADMINTON_CROPS_ROOT', '')


def split_matches(cfg, split, all_matches):
    """Match ids of a split ('train' / 'val' / 'test'). TRAIN empty = everything not in VAL or TEST."""
    sp = cfg.DATASET.SPLIT
    val, test = [str(m) for m in sp.VAL], [str(m) for m in sp.TEST]
    train = [str(m) for m in sp.TRAIN] or [m for m in all_matches if m not in val and m not in test]
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test)), \
        'DATASET.SPLIT: a match appears in more than one split'
    return {'train': train, 'val': val, 'test': test}[split]


class BadmintonDataset(Dataset):
    def __init__(self, root, matches=None, use_views=(0, 2, 4, 7, 9), rallies=None,
                 j_regressor='J_regressor_h36m_correct.npy', img_size=384, ad_img_size=256, heatmap_size=96,
                 jitter_scale=0.0, jitter_shift=0.0, min_inside=1.0, view_groups=None,
                 exclude_rallies=None, max_per_rally=0):
        """
        matches: keep these match ids only (None = all)
        use_views: camera ids, in the order they appear in the output; files that do not
                   contain all of them are skipped (each player is covered by one camera group)
        view_groups: several such camera lists, e.g. one per player; a file is read with the first
                     group it fully contains (None = [use_views]). All groups have the same length.
        rallies: keep these 'match/rally' only (None = all)
        exclude_rallies: drop these 'match/rally'
        max_per_rally: keep at most this many frames per file, spread evenly (0 = all)
        jitter_scale / jitter_shift: random box scaling / shifting (the only augmentation; 0 = off)
        min_inside: a frame is kept if, in every camera of the file (used or not), at least this
                    fraction of joints is in the image
        """
        self.view_groups = [[int(v) for v in g] for g in (view_groups or [use_views])]
        assert len({len(g) for g in self.view_groups}) == 1, 'all view groups must have the same number of cameras'
        self.use_views = self.view_groups[0]     # views of the first group; per file: files[i]['use_views']
        self.img_size, self.ad_img_size, self.heatmap_size = img_size, ad_img_size, heatmap_size
        self.jitter_scale, self.jitter_shift = jitter_scale, jitter_shift
        self.j_regressor = j_regressor
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        # self.files[i]: dict of one rally/player; self.samples: (file index, row in that file)
        self.files, self.samples = [], []
        for path in sorted(glob(osp.join(root, '*', '*.npz'))):
            match = osp.basename(osp.dirname(path))
            if matches is not None and match not in matches:
                continue
            meta = dict(np.load(path))
            rally = str(meta['rally'])
            if rallies is not None and f'{match}/{rally}' not in rallies:
                continue
            if exclude_rallies and f'{match}/{rally}' in exclude_rallies:
                continue
            cams = meta['cams'].tolist()
            group = next((g for g in self.view_groups if all(v in cams for v in g)), None)
            if group is None:
                continue
            meta['use_views'] = group
            meta['view_idx'] = np.array([cams.index(v) for v in group])
            meta['match'], meta['rally'], meta['player'] = match, rally, int(meta['player'])
            meta['pack'] = path[:-len('.npz')] + '.pack'
            # judged on every camera stored in the file, not only the used ones, so that runs
            # with fewer views train and test on exactly the same frames
            keep = np.nonzero((meta['inside'] >= min_inside).all(1))[0]
            if max_per_rally and len(keep) > max_per_rally:
                keep = keep[np.linspace(0, len(keep) - 1, max_per_rally).round().astype(int)]
            if len(keep) == 0:
                continue
            self.files.append(meta)
            self.samples += [(len(self.files) - 1, int(k)) for k in keep]
        self.smpl = None   # created lazily inside each worker

    def __len__(self):
        return len(self.samples)

    @property
    def augment(self):
        return self.jitter_scale > 0 or self.jitter_shift > 0

    def disable_augmentation(self):
        self.jitter_scale = self.jitter_shift = 0.0

    def _smpl(self):
        if self.smpl is None:
            self.smpl = smplx.SMPL(osp.join(BASE_DATA_DIR, 'SMPL_NEUTRAL.pkl'))
            self.J = torch.from_numpy(np.load(osp.join(BASE_DATA_DIR, self.j_regressor))).float()
        return self.smpl

    def _read(self, meta, k, c):
        with open(meta['pack'], 'rb') as f:
            f.seek(int(meta['offsets'][k, c]))
            buf = f.read(int(meta['lengths'][k, c]))
        img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _center_scale(self, box):
        x0, y0, x1, y1 = box
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float64)
        w, h = x1 - x0, y1 - y0
        if self.augment:
            rng = np.random.default_rng()   # fresh entropy: independent across workers and frames
            s = 1 + rng.uniform(-self.jitter_scale, self.jitter_scale)
            c = c + rng.uniform(-self.jitter_shift, self.jitter_shift, 2) * np.array([w, h])
            w, h = w * s, h * s
        scale_max = max(w * MARGIN / 200, h * MARGIN / 200)
        scale_ori = np.array([scale_max, scale_max])
        scale_vit = expand_to_aspect_ratio(scale_ori) / 200
        return c, scale_ori, scale_vit

    def __getitem__(self, idx):
        return self.get(*self.samples[idx])

    @torch.no_grad()
    def get(self, fi, k):
        """Target dict of row k of file fi."""
        meta = self.files[fi]
        vi = meta['view_idx']
        V = len(vi)
        S, S_ad = self.img_size, self.ad_img_size
        Rs, ts, Ks = meta['R'][vi], meta['t'][vi], meta['K'][vi]

        # GT: H36M joints of the world-space mesh, then pose / vertices in each camera frame
        smpl = self._smpl()
        bp = meta['body_pose'][k]
        beta = torch.from_numpy(meta['beta'])[None]
        R_go = cv2.Rodrigues(bp[:3].astype(np.float64))[0]
        out_w = smpl(global_orient=torch.from_numpy(bp[None, :3]), body_pose=torch.from_numpy(bp[None, 3:]), betas=beta)
        joints_w = (self.J @ out_w.vertices[0]).numpy() + meta['trans'][k]            # (17,3)
        go_c = np.stack([cv2.Rodrigues(R.astype(np.float64) @ R_go)[0].reshape(3) for R in Rs]).astype(np.float32)
        pose_c = np.concatenate([go_c, np.repeat(bp[None, 3:], V, 0)], 1)               # (V,72)
        verts_c = smpl(global_orient=torch.from_numpy(pose_c[:, :3]), body_pose=torch.from_numpy(pose_c[:, 3:]),
                       betas=beta.expand(V, -1)).vertices                               # (V,6890,3), no translation

        inp = np.zeros((V, 3, S, S), np.float32)
        ad_inp = np.zeros((V, 3, S_ad, S_ad), np.float32)
        trans_ad_all = np.zeros((V, 2, 3), np.float32)
        aug_trans_all = np.zeros((V, 3, 3), np.float32)
        c_3d = np.zeros((V, 17, 3), np.float32)
        c_2d_trans = np.zeros((V, 17, 2), np.float32)
        joints_vis = np.ones((V, 17), np.float32)
        for v, c in enumerate(vi):
            img = self._read(meta, k, c)
            x0, y0 = meta['crop_xy0'][k, c]
            to_full = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], np.float64)   # crop coords -> full image coords
            center, scale_ori, scale_vit = self._center_scale(meta['bbox'][k, c])

            trans = get_affine_transform(center, scale_ori, 0, (S, S))               # full image -> 384
            inp[v] = self.transform(cv2.warpAffine(img, trans @ to_full, (S, S), flags=cv2.INTER_LINEAR)).numpy()
            trans_ad = get_affine_transform(center, scale_vit, 0, (S_ad, S_ad))      # full image -> 256
            ad_inp[v] = self.transform(cv2.warpAffine(img, trans_ad @ to_full, (S_ad, S_ad),
                                                      flags=cv2.INTER_LINEAR)).numpy()
            trans_ad_all[v] = trans_ad
            aug = np.eye(3)
            aug[:2] = trans
            aug_trans_all[v] = np.diag([self.heatmap_size / S, self.heatmap_size / S, 1]) @ aug

            c_3d[v] = joints_w @ Rs[v].T + ts[v]
            uv = c_3d[v] @ Ks[v].T
            uv = uv[:, :2] / uv[:, 2:3]
            c_2d_trans[v] = uv @ trans[:, :2].T + trans[:, 2]
            out = (c_2d_trans[v] < 0).any(1) | (c_2d_trans[v] >= S).any(1)
            joints_vis[v, out] = 0

        return {
            'inp': torch.from_numpy(inp),
            'ad_inp': torch.from_numpy(ad_inp),
            'trans_ad': torch.from_numpy(trans_ad_all),
            'aug_trans': torch.from_numpy(aug_trans_all),
            'camera_param': {'R': torch.from_numpy(Rs).float(),
                             't': torch.from_numpy(ts).float(),
                             'K': torch.from_numpy(Ks).float()},
            'joints_vis': torch.from_numpy(joints_vis),
            'c_3d': torch.from_numpy(c_3d),
            'c_2d_trans': torch.from_numpy(c_2d_trans),
            'pose_c': torch.from_numpy(pose_c),
            'shape_c': beta.expand(V, -1).clone(),
            'verts': verts_c,
        }


class FakeBadmintonDataset(Dataset):
    """Random data with the keys, shapes and file bookkeeping of BadmintonDataset.

    Cameras stand on a circle looking at a random skeleton near the origin, so the
    geometry code (triangulation, projection) gets valid numbers. Images are noise.
    """

    def __init__(self, matches=('fake_1', 'fake_2'), rallies_per_match=2, frames_per_rally=40,
                 use_views=(0, 2, 4, 7, 9), img_size=384, ad_img_size=256, heatmap_size=96, stride=5, seed=0):
        self.use_views = [int(v) for v in use_views]
        self.img_size, self.ad_img_size, self.heatmap_size = img_size, ad_img_size, heatmap_size
        self.seed = seed
        self.files, self.samples = [], []
        V = len(self.use_views)
        ang = np.linspace(0, 2 * np.pi, V, endpoint=False)
        R = np.stack([cv2.Rodrigues(np.array([0, a, 0.]))[0] for a in ang]).astype(np.float32)
        t = np.tile(np.array([0, 0, 6.], np.float32), (V, 1))          # subject 6 m in front of every camera
        K = np.tile(np.array([[1500, 0, 960], [0, 1500, 600], [0, 0, 1]], np.float32), (V, 1, 1))
        for match in matches:
            for r in range(rallies_per_match):
                # frames_per_rally shrinks with r so rallies have different lengths
                n = max(frames_per_rally - 7 * r, 1)
                self.files.append({'match': str(match), 'rally': f'1_00_{r + 1:02d}', 'player': 0, 'stride': stride,
                                   'frames': np.arange(n) * stride, 'R': R, 't': t, 'K': K,
                                   'use_views': self.use_views})
                self.samples += [(len(self.files) - 1, k) for k in range(n)]

    def __len__(self):
        return len(self.samples)

    augment = False

    def disable_augmentation(self):
        pass

    def __getitem__(self, idx):
        return self.get(*self.samples[idx])

    def get(self, fi, k):
        meta = self.files[fi]
        V = len(self.use_views)
        S, S_ad = self.img_size, self.ad_img_size
        g = torch.Generator().manual_seed(self.seed * 1000003 + fi * 10007 + k)
        R, t, K = (torch.from_numpy(meta[n]) for n in ('R', 't', 'K'))

        joints_w = torch.randn(17, 3, generator=g) * 0.3                       # skeleton within ~1 m
        c_3d = torch.einsum('vij,kj->vki', R, joints_w) + t[:, None]           # (V,17,3)
        uv = torch.einsum('vij,vkj->vki', K, c_3d / c_3d[..., 2:])[..., :2]    # full-image pixels

        center = uv.mean(1).numpy()
        scale = np.array([2.0, 2.0])                                           # 400 px box
        trans_ad = np.stack([get_affine_transform(c, expand_to_aspect_ratio(scale) / 200, 0, (S_ad, S_ad))
                             for c in center])
        trans = np.stack([get_affine_transform(c, scale, 0, (S, S)) for c in center])
        aug_trans = np.tile(np.eye(3), (V, 1, 1))
        aug_trans[:, :2] = trans
        aug_trans = np.diag([self.heatmap_size / S, self.heatmap_size / S, 1]) @ aug_trans
        trans_t = torch.from_numpy(trans).float()
        c_2d_trans = torch.einsum('vij,vkj->vki', trans_t[:, :, :2], uv) + trans_t[:, None, :, 2]

        pose_c = torch.randn(V, 72, generator=g) * 0.2
        return {
            'inp': torch.randn(V, 3, S, S, generator=g),
            'ad_inp': torch.randn(V, 3, S_ad, S_ad, generator=g),
            'trans_ad': torch.from_numpy(trans_ad).float(),
            'aug_trans': torch.from_numpy(aug_trans).float(),
            'camera_param': {'R': R.clone(), 't': t.clone(), 'K': K.clone()},
            'joints_vis': ((c_2d_trans >= 0) & (c_2d_trans < S)).all(-1).float(),
            'c_3d': c_3d,
            'c_2d_trans': c_2d_trans,
            'pose_c': pose_c,
            'shape_c': (torch.randn(1, 10, generator=g) * 0.5).expand(V, -1).clone(),
            'verts': torch.randn(V, 6890, 3, generator=g) * 0.3,
        }


def view_groups(cfg):
    """DATASET.VIEW_GROUPS, or the single group DATASET.USE_VIEWS. Every group has NUM_VIEWS cameras."""
    groups = [list(g) for g in cfg.DATASET.VIEW_GROUPS] or [list(cfg.DATASET.USE_VIEWS)]
    assert all(len(g) == cfg.DATASET.NUM_VIEWS for g in groups), \
        f'DATASET.NUM_VIEWS ({cfg.DATASET.NUM_VIEWS}) must equal the size of every camera group {groups}: ' \
        f'the fuser is built for NUM_VIEWS views'
    return groups


def val_rallies(cfg):
    """'match/rally' names listed in DATASET.SPLIT.VAL_RALLIES (None when it is not set)."""
    path = cfg.DATASET.SPLIT.VAL_RALLIES
    if not path:
        return None
    if not osp.isabs(path):
        path = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), path)
    with open(path) as f:
        return f.read().split()


def build_badminton_dataset(cfg, split, rallies=None, augment=False):
    """Per-frame dataset of one split ('train' / 'val' / 'test').

    augment: apply DATASET.JITTER_SCALE / JITTER_SHIFT (training loaders only).
    With DATASET.SPLIT.VAL_RALLIES the val split is those rallies of the train matches
    (DATASET.SPLIT.VAL_PER_RALLY frames each) and the train split leaves them out.
    """
    groups = view_groups(cfg)
    common = dict(use_views=groups[0], img_size=cfg.DATASET.IMG_SIZE,
                  ad_img_size=cfg.DATASET.AD_IMG_SIZE, heatmap_size=cfg.DATASET.HEATMAP_SIZE)
    if cfg.DATASET.BADMINTON_FAKE:
        names = {'train': ('fake_train_1', 'fake_train_2'), 'val': ('fake_val_1',), 'test': ('fake_test_1',)}
        return FakeBadmintonDataset(matches=names[split], **common)

    root = resolve_badminton_root(cfg)
    assert root and osp.isdir(root), \
        f'badminton crops not found at "{root}": set DATASET.BADMINTON_ROOT or BADMINTON_CROPS_ROOT ' \
        f'(or DATASET.BADMINTON_FAKE: True to run on random data)'
    all_matches = sorted(d for d in os.listdir(root) if osp.isdir(osp.join(root, d)))
    held_out = val_rallies(cfg)
    is_val = split == 'val'
    extra = {}
    if held_out is not None:
        if is_val:
            split = 'train'                       # the held-out rallies belong to the train matches
            rallies = [r for r in held_out if rallies is None or r in rallies]
        elif split == 'train':
            extra['exclude_rallies'] = set(held_out)
    if is_val:
        extra['max_per_rally'] = cfg.DATASET.SPLIT.VAL_PER_RALLY
    if augment:
        extra.update(jitter_scale=cfg.DATASET.JITTER_SCALE, jitter_shift=cfg.DATASET.JITTER_SHIFT)
    return BadmintonDataset(root, matches=split_matches(cfg, split, all_matches), rallies=rallies,
                            j_regressor=cfg.J_regressor, view_groups=groups, **common, **extra)
