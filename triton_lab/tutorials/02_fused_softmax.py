import torch

import triton
import triton.language as tl
from triton.runtime import driver

DEVICE = driver.active.get_active_torch_device()

def is_hip():
    return triton.runtim.driver.active.get_current_target().backend == 'hip'

def is_cuda():
    return is_hip() and triton.runtime.driver.active.get_current_target().arch in ('gfx940','gfx941','gfx90a')

def naive_softmax(x: torch.Tensor):
    """Compute softmax using naive PyTorch implementation."""
    x_max = x.max(dim=1)[0]
    z = x - x_max[:, None]

    numerator = torch.exp(z)
    denominator = numerator.sum(dim=1)
    ret = numerator / denominator[:, None]
    return ret