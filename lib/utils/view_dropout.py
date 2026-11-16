"""
Removing cameras from a batch: view dropout in training (TRAIN.VIEW_DROPOUT) and the
"one camera missing" test in infer_badminton.py (--drop_view).

Both work on a target whose time axis is already folded, i.e. every tensor is (N, V, ...)
with N = B*T (sequences) or B (single frames). The cameras are removed from every tensor,
so the model (fuser, decoder, temporal attention) and the loss only see the kept ones.
"""
import torch

# meta holds strings and per-window values; only its camera ids have a view axis
META_KEY = 'meta'


def select_views(target, keep):
    """Copy of target with only the cameras at positions `keep` (1-D long tensor or list) of the view axis.

    Every tensor outside target['meta'] is indexed on axis 1, nested dicts (camera_param) included;
    target['meta']['view_ids'], when present, is indexed on its last axis.
    """
    keep = torch.as_tensor(keep, dtype=torch.long)

    def take(x):
        if isinstance(x, dict):
            return {k: take(v) for k, v in x.items()}
        if torch.is_tensor(x):
            assert x.dim() >= 2, f'expected (N, V, ...), got {tuple(x.shape)}'
            return x.index_select(1, keep.to(x.device))
        return x

    out = {k: (v if k == META_KEY else take(v)) for k, v in target.items()}
    if isinstance(target.get(META_KEY), dict) and torch.is_tensor(target[META_KEY].get('view_ids')):
        ids = target[META_KEY]['view_ids']
        out[META_KEY] = dict(target[META_KEY], view_ids=ids.index_select(ids.dim() - 1, keep.to(ids.device)))
    return out


def n_views(target):
    """Number of cameras V of a folded target."""
    return target['c_3d'].shape[1]


def sample_dropout(n_view, prob, num, rng):
    """Positions of the cameras to keep, or None for no dropout this time.

    With probability prob, `num` cameras out of n_view are removed, chosen uniformly at random.
    At least 2 cameras are always kept (the fuser triangulates). rng: numpy Generator.
    """
    if prob <= 0 or num <= 0 or rng.random() >= prob:
        return None
    num = min(num, n_view - 2)
    if num <= 0:
        return None
    drop = set(rng.choice(n_view, num, replace=False).tolist())
    return [v for v in range(n_view) if v not in drop]


def drop_position(n_view, pos):
    """Positions kept when the camera at position pos (0 .. n_view-1) is removed."""
    assert 0 <= pos < n_view, f'camera position {pos} out of range for {n_view} cameras'
    assert n_view - 1 >= 2, 'at least 2 cameras must remain'
    return [v for v in range(n_view) if v != pos]
