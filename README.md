# TempAttn_HeatFormer

Temporal attention on top of [HeatFormer](https://github.com/kyotovision-public/HeatFormer) (CVPR 2025) for multi-view human mesh recovery of badminton players.

HeatFormer looks at one frame at a time. We add an attention layer across time inside its neural optimizer, so each frame can use features from the frames before and after it in the same clip. The new layer starts as an identity mapping: before training, the output is exactly that of the original HeatFormer. With the feature switched off, the code runs the original HeatFormer.

## Quick start

On the lab's shared server, follow [docs/setup.md](docs/setup.md) the first time (about 20 minutes). After that, each session:

```bash
cd /train-data-5-hdd/$USER/TempAttn_HeatFormer
source env.sh        # sets paths and the Python environment

# Original HeatFormer with the official weights, inference on the test split
python infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --out outputs/infer/official --gpu 0

# Train temporal attention, starting from the official weights
python train_badminton.py --cfg configs/badminton_temporal.yaml --name temporal_v1 --gpu 0

# Inference with the trained weights
python infer_badminton.py --cfg configs/badminton_temporal.yaml --split test \
    --weights outputs/runs/temporal_v1/best.pth --out outputs/infer/temporal_v1 --gpu 0
```

`--gpu` takes the number of one free GPU as shown by `nvidia-smi`; replace `0` with it. The scripts stop with an error when no GPU is given, so a run never lands on someone else's GPU by default.

## Documentation

The documents below are written in Traditional Chinese.

| Document | Contents |
|---|---|
| [docs/setup.md](docs/setup.md) | Getting started: code, environment and data on the shared server, checks, common errors |
| [docs/temporal.md](docs/temporal.md) | Usage: commands, data format, model interface, inference output fields |
| [docs/settings.md](docs/settings.md) | Configs: differences from the official ones, how to tune each parameter, how to run an ablation |
| [docs/model_changes.md](docs/model_changes.md) | Model changes: every code difference from the official HeatFormer |
| [docs/temporal_notes.md](docs/temporal_notes.md) | Design decisions, test results, memory and speed, known issues |

## Layout

```
configs/
  badminton_baseline.yaml     original HeatFormer (control)
  badminton_temporal.yaml     with temporal attention
train_badminton.py            training entry point
infer_badminton.py            inference entry point; both models write the same format
env.sh                        environment for the shared server
lib/models/temporal.py              temporal attention module
lib/models/HeatFormer_temporal.py   HeatFormer with temporal attention
lib/dataset/badminton*.py           badminton data (per frame and per sequence)
tests/                        unit tests: python -m unittest discover -s tests
tools/                        development checks
outputs/                      all outputs (not tracked by git)
```

Most files of the original HeatFormer are unchanged, including `train.py`, `eval.py`, `eval_BEHAVE.py`, `asset/`, the original files in `environment/` and the original model code. Three files gained branches that are off by default: `lib/core/config.py` has new config options, and `lib/core/trainer.py` and `lib/dataset/data_loaders.py` take a new path only when temporal attention or the badminton data is selected. For the original Human3.6M / MPI-INF-3DHP usage, see the [original README](https://github.com/kyotovision-public/HeatFormer#readme).

## Acknowledgements and license

This project builds on HeatFormer by Yuto Matsubara and Ko Nishino, released under the MIT License; see [LICENSE](LICENSE). If you use this project, please cite the original paper:

```bibtex
@InProceedings{Ymatsubara_2025_CVPR,
    author    = {Matsubara, Yuto and Nishino, Ko},
    title     = {HeatFormer: A Neural Optimizer for Multiview Human Mesh Recovery},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2025},
}
```

The SMPL model is subject to its own [license](https://smpl.is.tue.mpg.de/) and is not included in this repository.
