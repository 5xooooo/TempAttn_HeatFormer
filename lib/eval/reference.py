"""
Reference ("ground truth") joints for evaluation, in the same layout as the predictions:
H36M 17 joints in each camera frame, metres, (N, V, 17, 3), for the frames and cameras of one
prediction file.

Sources:
    '1103'  1103_smpl, the optimisation-based MAMMA reconstruction already converted to SMPL, as
            stored by infer_badminton.py in `gt_joints` (target['c_3d'] of the crops). Note: the
            fine-tuned models were trained on these same reconstructions.

A source is a function (pred: dict of arrays from one prediction .npz, key: (match, rally, player))
-> (joints (N, V, 17, 3), valid (N,) bool). Add new sources to SOURCES.
"""
import numpy as np


def reference_1103(pred, key):
    joints = np.asarray(pred['gt_joints'])
    return joints, np.isfinite(joints).all(axis=(1, 2, 3))


SOURCES = {'1103': reference_1103}


def load_reference(source, pred, key):
    if source not in SOURCES:
        raise ValueError(f'unknown reference {source!r}; choose from {sorted(SOURCES)}')
    return SOURCES[source](pred, key)
