import os

NO_GPU_MSG = ('No GPU selected. Pick a free one with nvidia-smi, then pass --gpu N '
              '(or set CUDA_VISIBLE_DEVICES=N).')


def select_gpu(gpu=None):
    """Make exactly one GPU visible to this process; call it before anything touches CUDA.

    gpu: the --gpu value. It wins over CUDA_VISIBLE_DEVICES. When it is None,
    CUDA_VISIBLE_DEVICES must already be set, so a run never falls back to GPU 0 unnoticed.
    GPU numbers follow nvidia-smi (CUDA_DEVICE_ORDER=PCI_BUS_ID).
    Returns the value of CUDA_VISIBLE_DEVICES.
    """
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('select_gpu() must run before CUDA is initialised')

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    elif not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise SystemExit(NO_GPU_MSG)
    return os.environ['CUDA_VISIBLE_DEVICES']
