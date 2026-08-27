import os
from pathlib import Path
from typing import List, Optional, Tuple, Union, Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.hls_loader import load_hls_raster
from src.preprocessing.normalization import normalize_hls_reflectance
from src.preprocessing.noise import add_gaussian_noise

class HLSPatchDataset(Dataset):
    """
    PyTorch Dataset for 4-band NASA HLS satellite patches (64x64).
    Supports on-the-fly in-memory Gaussian noise injection for denoising training.
    """
    def __init__(
        self,
        file_paths: List[Union[str, Path]],
        noise_std: float = 0.05,
        is_train: bool = True,
        transform = None
    ):
        self.file_paths = [Path(p) for p in file_paths if Path(p).exists()]
        self.noise_std = noise_std
        self.is_train = is_train
        self.transform = transform

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        file_path = self.file_paths[idx]
        arr, meta = load_hls_raster(file_path)

        # Check and ensure 4 x 64 x 64
        if arr.shape[1] != 64 or arr.shape[2] != 64:
            # Crop or pad to 64x64 if necessary
            arr = self._adjust_shape(arr, (64, 64))

        if arr.shape[0] < 4:
            # Pad channel dimension up to 4 if less than 4
            pad_c = np.zeros((4 - arr.shape[0], 64, 64), dtype=arr.dtype)
            arr = np.concatenate([arr, pad_c], axis=0)
        elif arr.shape[0] > 4:
            arr = arr[:4, :, :]

        clean_tensor = torch.from_numpy(arr).float()

        if self.transform:
            clean_tensor = self.transform(clean_tensor)

        if self.is_train and self.noise_std > 0.0:
            noisy_tensor = add_gaussian_noise(clean_tensor, noise_std=self.noise_std)
        else:
            noisy_tensor = clean_tensor.clone()

        return noisy_tensor, clean_tensor, meta

    def _adjust_shape(self, arr: np.ndarray, target_shape: Tuple[int, int] = (64, 64)) -> np.ndarray:
        c, h, w = arr.shape
        th, tw = target_shape
        
        # Center crop or pad
        if h >= th and w >= tw:
            sy = (h - th) // 2
            sx = (w - tw) // 2
            return arr[:, sy:sy+th, sx:sx+tw]
        else:
            padded = np.zeros((c, th, tw), dtype=arr.dtype)
            padded[:, :min(h, th), :min(w, tw)] = arr[:, :min(h, th), :min(w, tw)]
            return padded
