"""
Hard-frame subset: the frames with the fastest motion in the reference.

Score of a frame = mean joint acceleration magnitude of the reference (mm/s^2), including the global
trajectory, so jumps and lunges count as well as fast strokes. Views are rotations of the same
motion, so the score is averaged over views. The subset is the top `fraction` of all scored frames
of the evaluation set (one threshold for the whole set, not per rally). Frames without a defined
acceleration (ends of a run of consecutive frames) are never hard.
"""
import numpy as np

from lib.eval.metrics import accel, nanmean


def motion_score(ref_joints, frame_indices, step=None):
    """(N, V, J, 3) reference joints -> (N,) score in mm/s^2, NaN where undefined."""
    a = accel(ref_joints, frame_indices, step, root_rel=False)          # (N, V)
    return nanmean(a, axis=1) if a.ndim == 2 else a


def hard_threshold(scores, fraction=0.1):
    """Score above which a frame is in the top `fraction` of all finite scores."""
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return np.inf
    return float(np.quantile(s, 1 - fraction))


def hard_mask(scores, threshold):
    """Boolean mask of hard frames; NaN scores are False."""
    s = np.asarray(scores, dtype=np.float64)
    return np.isfinite(s) & (s >= threshold)
