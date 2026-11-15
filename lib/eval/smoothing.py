"""
Gaussian smoothing along time: the post-processing baseline that temporal attention is compared with.

The filter runs separately on every run of consecutive samples (see metrics.segments), so it never
mixes frames across a gap. Edges use mode='nearest'. sigma is in samples (one sample = `step` video
frames = 0.1 s for the current crops); sigma 0 returns the input unchanged.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from lib.eval.metrics import frame_step, segments


def gaussian_smooth(x, frame_indices, sigma, step=None):
    """Smooth x (N, ...) along axis 0 within each run of consecutive frames."""
    if sigma <= 0:
        return x.copy()
    step = frame_step(frame_indices) if step is None else step
    out = x.astype(np.float64)
    for idx in segments(frame_indices, step):
        if len(idx) > 1:
            out[idx] = gaussian_filter1d(out[idx], sigma, axis=0, mode='nearest')
    return out.astype(x.dtype)
