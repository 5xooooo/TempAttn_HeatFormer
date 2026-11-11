import torch

# Keys that describe the whole sequence instead of each frame; fold_time leaves them alone.
PASS_THROUGH_KEYS = ('meta',)


def _seq_len(x):
    """T of the first tensor found in a (nested) dict."""
    if torch.is_tensor(x):
        return x.shape[1]
    for k, v in x.items():
        if k in PASS_THROUGH_KEYS:
            continue
        if torch.is_tensor(v) or isinstance(v, dict):
            return _seq_len(v)
    raise ValueError('no tensor found in target')


def _fold(x, T):
    if torch.is_tensor(x):
        assert x.dim() >= 2 and x.shape[1] == T, f'expected (B, {T}, ...), got {tuple(x.shape)}'
        return x.reshape(x.shape[0] * T, *x.shape[2:])
    if isinstance(x, dict):
        return {k: v if k in PASS_THROUGH_KEYS else _fold(v, T) for k, v in x.items()}
    return x


def fold_time(target):
    """(B, T, ...) -> (B*T, ...) for every tensor in target, nested dicts included.

    Order is (b t): the T frames of sequence 0 come first, then sequence 1, ...
    target['meta'] is returned unchanged.
    Returns (folded target, T). The input dict is not modified.
    """
    T = _seq_len(target)
    return _fold(target, T), T


def unfold_time(x, T, n_view=None):
    """Inverse of fold_time: (B*T, ...) -> (B, T, ...). Accepts a tensor or a (nested) dict.

    Model outputs are flattened over views as well, (B*T*V, ...); pass n_view=V to get
    (B, T, V, ...) for those. Non-tensor entries (e.g. a scalar loss) are returned as they are.
    """
    if torch.is_tensor(x):
        if x.dim() == 0:
            return x
        per_seq = T if n_view is None else T * n_view
        assert x.shape[0] % per_seq == 0, f'first dim {x.shape[0]} is not a multiple of {per_seq}'
        lead = (T,) if n_view is None else (T, n_view)
        return x.reshape(x.shape[0] // per_seq, *lead, *x.shape[1:])
    if isinstance(x, dict):
        return {k: v if k in PASS_THROUGH_KEYS else unfold_time(v, T, n_view) for k, v in x.items()}
    return x
