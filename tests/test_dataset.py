import pytest
import numpy as np
import torch
from pathlib import Path
import tempfile
from models.autoencoder.dataset import HLSPatchDataset

def test_dataset_loading(tmp_path):
    """Verify HLSPatchDataset loading with mock npz files."""
    # Create temporary mock npz files
    file_paths = []
    for i in range(3):
        p_path = tmp_path / f"test_patch_{i}.npz"
        mock_data = np.random.uniform(0.0, 1.0, (4, 64, 64)).astype(np.float32)
        np.savez(p_path, patch=mock_data)
        file_paths.append(p_path)

    ds = HLSPatchDataset(file_paths=file_paths, noise_std=0.05, is_train=True)
    assert len(ds) == 3

    noisy, clean, meta = ds[0]
    assert noisy.shape == (4, 64, 64)
    assert clean.shape == (4, 64, 64)
    assert isinstance(noisy, torch.Tensor)
    assert isinstance(clean, torch.Tensor)
