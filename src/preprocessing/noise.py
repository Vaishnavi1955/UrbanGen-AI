import numpy as np
import torch
from typing import Union

def add_gaussian_noise(
    tensor_or_array: Union[torch.Tensor, np.ndarray],
    noise_std: float = 0.05,
    clip_min: float = 0.0,
    clip_max: float = 1.0
) -> Union[torch.Tensor, np.ndarray]:
    """
    Adds Gaussian noise in memory for denoising autoencoder training.
    Does not modify disk files. Output remains clamped to [clip_min, clip_max].
    """
    if isinstance(tensor_or_array, torch.Tensor):
        noise = torch.randn_like(tensor_or_array) * noise_std
        noisy = tensor_or_array + noise
        return torch.clamp(noisy, min=clip_min, max=clip_max)
    else:
        arr = np.asarray(tensor_or_array, dtype=np.float32)
        noise = np.random.normal(loc=0.0, scale=noise_std, size=arr.shape).astype(np.float32)
        noisy = arr + noise
        return np.clip(noisy, clip_min, clip_max)
