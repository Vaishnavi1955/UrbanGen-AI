import pytest
import numpy as np
import torch
from src.preprocessing.normalization import normalize_hls_reflectance, min_max_normalize
from src.preprocessing.noise import add_gaussian_noise

def test_hls_reflectance_normalization():
    """Verify scaling of raw 16-bit reflectance (0-10000) to [0.0, 1.0]."""
    raw_np = np.array([0, 5000, 10000, 12000], dtype=np.float32)
    norm_np = normalize_hls_reflectance(raw_np)

    assert norm_np[0] == 0.0
    assert norm_np[1] == 0.5
    assert norm_np[2] == 1.0
    assert norm_np[3] == 1.0  # Clipped

def test_hls_reflectance_normalization_torch():
    """Verify PyTorch tensor normalization."""
    raw_torch = torch.tensor([0.0, 2500.0, 10000.0])
    norm_torch = normalize_hls_reflectance(raw_torch)
    assert norm_torch[0].item() == 0.0
    assert norm_torch[1].item() == 0.25
    assert norm_torch[2].item() == 1.0

def test_gaussian_noise_in_memory():
    """Verify Gaussian noise is injected within [0, 1] bounds without altering clean tensor."""
    clean = torch.ones(4, 64, 64) * 0.5
    noisy = add_gaussian_noise(clean, noise_std=0.05)
    assert noisy.shape == clean.shape
    assert not torch.equal(noisy, clean)
    assert noisy.min() >= 0.0 and noisy.max() <= 1.0
    # Clean remains unchanged
    assert torch.all(clean == 0.5)
