"""
Per-frame evaluation metrics for badminton sequences.

All functions take joints in metres, shape (N, ..., J, 3) with time on the first axis, and return
per-frame values in millimetres (MPJPE, PA-MPJPE) or mm/s^2 (accelerations), shape (N, ...).

Time: the crops keep every `step`-th video frame (step 5 at 50 fps = 0.1 s between samples).
Accelerations are second differences over consecutive samples, divided by dt^2 with
dt = step / fps. They are only defined where the previous and the next sample both exist with
the same spacing; elsewhere (ends of a rally, gaps in frame_indices) the value is NaN, so averages
must use np.nanmean.
"""
import warnings

import numpy as np

FPS = 50        # video frame rate of the badminton recordings
ROOT = 0        # pelvis in the H36M 17-joint order used by HeatFormer


def nanmean(x, axis=None):
    """np.nanmean without the 'Mean of empty slice' warning (all-NaN slices give NaN, as expected
    for frames without a defined acceleration)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(x, axis=axis)


def root_relative(joints, root=ROOT):
    """Subtract the root joint: (..., J, 3) -> (..., J, 3)."""
    return joints - joints[..., root:root + 1, :]


def mpjpe(pred, ref, root=ROOT):
    """Mean per-joint position error after aligning the roots, in mm: (..., J, 3) -> (...)."""
    return np.linalg.norm(root_relative(pred, root) - root_relative(ref, root), axis=-1).mean(-1) * 1000


def procrustes_align(pred, ref):
    """Similarity transform (scale, rotation, translation) of each pose in pred onto ref, batched.
    pred, ref: (..., J, 3). Returns pred aligned, same shape. Same solution as
    lib.utils.eval_utils.compute_similarity_transform."""
    shape = pred.shape
    p = pred.reshape(-1, shape[-2], 3).astype(np.float64)
    r = ref.reshape(-1, shape[-2], 3).astype(np.float64)
    mu_p, mu_r = p.mean(1, keepdims=True), r.mean(1, keepdims=True)
    x, y = p - mu_p, r - mu_r
    K = np.einsum('nji,njk->nik', x, y)                         # (n, 3, 3) = x^T y
    U, _, Vh = np.linalg.svd(K)
    V = np.swapaxes(Vh, 1, 2)
    Z = np.tile(np.eye(3), (len(p), 1, 1))
    Z[:, 2, 2] = np.sign(np.linalg.det(np.einsum('nij,nkj->nik', U, V)))   # det(U V^T): no reflection
    R = V @ Z @ np.swapaxes(U, 1, 2)                            # rotates x onto y: R x_j ~ y_j
    scale = np.einsum('nii->n', R @ K) / (x ** 2).sum((1, 2))
    aligned = scale[:, None, None] * np.einsum('nik,njk->nji', R, x) + mu_r
    return aligned.reshape(shape).astype(pred.dtype)


def pa_mpjpe(pred, ref, root=ROOT):
    """MPJPE after Procrustes alignment of the root-relative poses, in mm: (..., J, 3) -> (...)."""
    p, r = root_relative(pred, root), root_relative(ref, root)
    return np.linalg.norm(procrustes_align(p, r) - r, axis=-1).mean(-1) * 1000


def frame_step(frame_indices):
    """Most common spacing between consecutive saved frames (5 for the current crops)."""
    d = np.diff(np.asarray(frame_indices))
    if len(d) == 0:
        return 1
    vals, counts = np.unique(d, return_counts=True)
    return int(vals[counts.argmax()])


def segments(frame_indices, step):
    """Split a sorted list of frame numbers into runs with constant spacing `step`.
    Returns a list of index arrays into frame_indices."""
    fi = np.asarray(frame_indices)
    if len(fi) == 0:
        return []
    breaks = np.flatnonzero(np.diff(fi) != step) + 1
    return np.split(np.arange(len(fi)), breaks)


def acceleration(joints, frame_indices, step=None, fps=FPS):
    """Second difference along time in m/s^2, (N, ..., 3) -> (N, ..., 3).
    Entry t is (x[t-1] - 2 x[t] + x[t+1]) / dt^2; NaN where t-1 or t+1 is missing."""
    step = frame_step(frame_indices) if step is None else step
    dt = step / fps
    acc = np.full(joints.shape, np.nan, dtype=np.float64)
    for idx in segments(frame_indices, step):
        if len(idx) < 3:
            continue
        x = joints[idx].astype(np.float64)
        acc[idx[1:-1]] = (x[:-2] - 2 * x[1:-1] + x[2:]) / dt ** 2
    return acc


def accel(joints, frame_indices, step=None, fps=FPS, root_rel=True):
    """Mean joint acceleration magnitude in mm/s^2: (N, ..., J, 3) -> (N, ...), NaN where undefined.
    root_rel=True measures body motion without the global trajectory (the usual 'Accel' / jitter)."""
    j = root_relative(joints) if root_rel else joints
    return np.linalg.norm(acceleration(j, frame_indices, step, fps), axis=-1).mean(-1) * 1000


def accel_error(pred, ref, frame_indices, step=None, fps=FPS, root_rel=True):
    """Mean over joints of |acc_pred - acc_ref| in mm/s^2: (N, ..., J, 3) -> (N, ...), NaN where undefined."""
    if root_rel:
        pred, ref = root_relative(pred), root_relative(ref)
    a_p = acceleration(pred, frame_indices, step, fps)
    a_r = acceleration(ref, frame_indices, step, fps)
    return np.linalg.norm(a_p - a_r, axis=-1).mean(-1) * 1000
