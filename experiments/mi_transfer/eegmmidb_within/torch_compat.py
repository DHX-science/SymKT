"""NumPy/PyTorch bridges that also work with older CUDA wheels.

The pre-existing CUDA environment uses PyTorch 2.0.1 with NumPy 2.x.  That
combination cannot use PyTorch's NumPy C bridge, although both libraries can
otherwise run correctly.  These small copies avoid that bridge by transferring
through a writable byte buffer.
"""

from __future__ import annotations

import numpy as np
import torch


def tensor_from_array(value, *, dtype, device=None):
    if dtype == torch.float32:
        array = np.asarray(value, dtype=np.float32)
    elif dtype == torch.float64:
        array = np.asarray(value, dtype=np.float64)
    elif dtype == torch.long:
        array = np.asarray(value, dtype=np.int64)
    elif dtype == torch.int64:
        array = np.asarray(value, dtype=np.int64)
    elif dtype == torch.int32:
        array = np.asarray(value, dtype=np.int32)
    else:
        raise TypeError(f"Unsupported compatibility dtype: {dtype}")
    array = np.ascontiguousarray(array)
    storage = bytearray(array.tobytes())
    tensor = torch.frombuffer(storage, dtype=dtype).reshape(array.shape)
    return tensor if device is None else tensor.to(device=device)


def tensor_to_numpy(value):
    # ``tolist`` avoids torch's NumPy C bridge; this is used only for small
    # prediction/feature outputs, never for the training signal input.
    return np.asarray(value.detach().cpu().tolist())
