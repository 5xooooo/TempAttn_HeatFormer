"""
Sequence dataset: one sample = T evenly spaced frames of one rally (one player, V cameras).

Wraps a per-frame dataset (lib/dataset/badminton.py). Every tensor of the per-frame
target gets a leading time axis, (T, V, ...), nested dicts included, plus
    target['meta'] = {
        'match': str, 'rally': str, 'player': int,
        'frame_indices': (T,) long   frame numbers in the rally video
        'view_ids': (V,) long        camera ids, same order as the V axis
    }
After a DataLoader: (B, T, V, ...); meta['match'] / meta['rally'] become lists of B strings.
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from lib.dataset.badminton import build_badminton_dataset


def stack_time(items):
    """List of T per-frame items (tensors or nested dicts of tensors) -> one item with a leading T axis."""
    first = items[0]
    if isinstance(first, dict):
        return {k: stack_time([it[k] for it in items]) for k in first}
    return torch.stack(items)


class BadmintonSequenceDataset(Dataset):
    def __init__(self, frame_dataset, seq_len=16, window_stride=8, cover_tail=False, max_per_rally=0,
                 frame_gap=0):
        """
        frame_dataset: BadmintonDataset / FakeBadmintonDataset. All T frames use the same views in the
                       same order. Box jitter, when the frame dataset has it on, is drawn per frame.
        seq_len: T
        max_per_rally: keep at most this many windows per rally and player, spread evenly (0 = all)
        window_stride: step between the starts of two windows of the same rally, counted in kept frames
        cover_tail: add one more window aligned to the end of each run so that no frame is left out
                    (for inference; training keeps the regular grid only)
        frame_gap: video frames between two consecutive frames of a window; 0 = the stride the crops
                   were built with (every kept frame). Must be a multiple of that stride. With crops of
                   stride 1 and frame_gap 5, the frames of a rally form 5 interleaved chains
                   (frame % 5), each windowed on its own, so every frame still gets a window.

        Windows never cross a rally, and never cross a gap inside a rally: the frames kept for a
        rally are first cut into runs with a constant frame step, and windows are taken inside
        each run. Runs shorter than seq_len are skipped.
        """
        self.frame_dataset = frame_dataset
        self.seq_len, self.window_stride = seq_len, window_stride

        rows = {}   # file index -> kept rows, in order
        for fi, k in frame_dataset.samples:
            rows.setdefault(fi, []).append(k)

        self.windows = []   # (file index, [rows of the T frames])
        for fi, ks in rows.items():
            first = len(self.windows)
            meta = frame_dataset.files[fi]
            step = int(frame_gap) or int(meta['stride'])
            assert step % int(meta['stride']) == 0, \
                f"FRAME_GAP {step} is not a multiple of the crop stride {meta['stride']}"
            chains = {}   # frame % step -> rows; a single chain when step == stride
            for k in ks:
                chains.setdefault(int(meta['frames'][k]) % step, []).append(k)
            for chain in chains.values():
                run = [chain[0]]
                for k in chain[1:] + [None]:
                    if k is not None and meta['frames'][k] - meta['frames'][run[-1]] == step:
                        run.append(k)
                        continue
                    starts = list(range(0, len(run) - seq_len + 1, window_stride))
                    if cover_tail and starts and starts[-1] + seq_len < len(run):
                        starts.append(len(run) - seq_len)
                    self.windows += [(fi, run[s:s + seq_len]) for s in starts]
                    run = [k]
            n = len(self.windows) - first
            if max_per_rally and n > max_per_rally:
                pick = ((np.arange(max_per_rally) + 0.5) * n / max_per_rally).astype(int)   # evenly spaced, centred
                self.windows[first:] = [self.windows[first + i] for i in pick]

    def __len__(self):
        return len(self.windows)

    def window_meta(self, idx):
        fi, ks = self.windows[idx]
        meta = self.frame_dataset.files[fi]
        return {
            'match': meta['match'],
            'rally': meta['rally'],
            'player': int(meta['player']),
            'frame_indices': torch.as_tensor([int(meta['frames'][k]) for k in ks], dtype=torch.long),
            'view_ids': torch.as_tensor(meta['use_views'], dtype=torch.long),
        }

    def __getitem__(self, idx):
        fi, ks = self.windows[idx]
        target = stack_time([self.frame_dataset.get(fi, k) for k in ks])
        target['meta'] = self.window_meta(idx)
        return target


def build_badminton_sequence_dataset(cfg, split, rallies=None, seq_len=None, window_stride=None, cover_tail=False,
                                     augment=False):
    """Windows of one split. For the val split, DATASET.SPLIT.VAL_PER_RALLY limits the windows per rally
    (the frames themselves are not thinned, otherwise no consecutive run would be left)."""
    tcfg = cfg.MODEL.TEMPORAL
    per_rally = cfg.DATASET.SPLIT.VAL_PER_RALLY if split == 'val' else 0
    if per_rally:
        cfg = cfg.clone()
        cfg.DATASET.SPLIT.VAL_PER_RALLY = 0
    return BadmintonSequenceDataset(
        build_badminton_dataset(cfg, split, rallies=rallies, augment=augment),
        seq_len=seq_len or tcfg.SEQ_LEN,
        window_stride=window_stride or tcfg.WINDOW_STRIDE,
        cover_tail=cover_tail,
        max_per_rally=per_rally,
        frame_gap=tcfg.FRAME_GAP,
    )


def use_sequences(cfg):
    """True when batches are (B, T, V, ...) windows; False when they are (B, V, ...) single frames
    (the original model, or HeatFormerTemporal with SEQ_LEN 1)."""
    return cfg.MODEL.TEMPORAL.ENABLE and cfg.MODEL.TEMPORAL.SEQ_LEN > 1


def get_badminton_loaders(cfg):
    """(train_loader, valid_loader) for TRAIN.DATASETS = ['badminton'].

    MODEL.TEMPORAL.ENABLE: batches are (B, T, V, ...) windows; otherwise (B, V, ...) single frames.
    """
    build = build_badminton_sequence_dataset if cfg.MODEL.TEMPORAL.ENABLE else build_badminton_dataset
    train_db, valid_db = build(cfg, 'train', augment=True), build(cfg, 'val')

    train_loader = DataLoader(train_db, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True, drop_last=True,
                              pin_memory=True, num_workers=cfg.NUM_WORKERS)
    valid_loader = DataLoader(valid_db, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=False, drop_last=True,
                              num_workers=cfg.NUM_WORKERS)
    return train_loader, valid_loader
