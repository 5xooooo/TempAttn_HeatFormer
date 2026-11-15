"""
Reference ("ground truth") joints for evaluation, in the same layout as the predictions:
H36M 17 joints in each camera frame, metres, (N, V, 17, 3), for the frames and cameras of one
prediction file.

Sources:
    '1103'  the 5-camera SMPL fits of 1103_smpl, as stored by infer_badminton.py in `gt_joints`
            (target['c_3d'] of the crops). Temporary reference until MAMMA is run. Note: the
            fine-tuned models were trained on these same fits.
    'mamma' optimisation-based reconstruction with MAMMA (SMPL-X); not available yet. It will be
            converted to SMPL, regressed to H36M joints and moved into each camera frame here.

A source is a function (pred: dict of arrays from one prediction .npz, key: (match, rally, player))
-> (joints (N, V, 17, 3), valid (N,) bool). Add new sources to SOURCES.
"""
import numpy as np


def reference_1103(pred, key):
    joints = np.asarray(pred['gt_joints'])
    return joints, np.isfinite(joints).all(axis=(1, 2, 3))


def reference_mamma(pred, key):
    raise NotImplementedError('MAMMA reference not available yet (see lib/eval/reference.py)')


SOURCES = {'1103': reference_1103, 'mamma': reference_mamma}


def load_reference(source, pred, key):
    if source not in SOURCES:
        raise ValueError(f'unknown reference {source!r}; choose from {sorted(SOURCES)}')
    return SOURCES[source](pred, key)
