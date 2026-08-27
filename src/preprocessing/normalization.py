import numpy as np
import torch
from typing import Union

HLS_SCALE_FACTOR = 0.0001

def normalize_hls_reflectance(
    data: Union[np.ndarray, torch.Tensor],
    scale_factor: float = HLS_SCALE_FACTOR,
    clip_min: float = 0.0,
    clip_max: float = 1.0
) -> Union[np.ndarray, torch.Tensor]:
    """
    Normalizes NASA HLS reflectance values to [0.0, 1.0].
    
    NASA HLS product stores surface reflectance as signed 16-bit integers
    with a scale factor of 0.0001 (valid reflectance [0, 10000]).
    """
    if isinstance(data, torch.Tensor):
        if data.max() > 1.0:
            norm = data.float() * scale_factor
        else:
            norm = data.float()
        return torch.clamp(norm, min=clip_min, max=clip_max)
    else:
        arr = np.asarray(data, dtype=np.float32)
        if arr.max() > 1.0:
            norm = arr * scale_factor
        else:
            norm = arr
        return np.clip(norm, clip_min, clip_max)

def min_max_normalize(
    data: Union[np.ndarray, torch.Tensor],
    eps: float = 1e-8
) -> Union[np.ndarray, torch.Tensor]:
    """Applies channel-wise or global min-max normalization to [0.0, 1.0]."""
    if isinstance(data, torch.Tensor):
        d_min = data.min()
        d_max = data.max()
        if (d_max - d_min) > eps:
            return (data - d_min) / (d_max - d_min)
        return torch.zeros_like(data)
    else:
        arr = np.asarray(data, dtype=np.float32)
        d_min = arr.min()
        d_max = arr.max()
        if (d_max - d_min) > eps:
            return (arr - d_min) / (d_max - d_min)
        return np.zeros_like(arr)
