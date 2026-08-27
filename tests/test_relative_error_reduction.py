import pytest
import numpy as np
from src.utils.metrics import (
    calculate_relative_reconstruction_error_reduction,
    calculate_difference_map,
    calculate_all_metrics
)

def test_relative_error_reduction():
    """Verify relative reconstruction error reduction computation."""
    noisy_mse = 0.10
    recon_mse = 0.02
    reduction = calculate_relative_reconstruction_error_reduction(noisy_mse, recon_mse)
    assert np.isclose(reduction, 0.80)  # 80% error variance reduction

def test_difference_map():
    """Verify absolute difference map computation."""
    a = np.array([[1.0, 0.5], [0.2, 0.8]], dtype=np.float32)
    b = np.array([[0.8, 0.5], [0.0, 1.0]], dtype=np.float32)
    diff = calculate_difference_map(a, b)
    assert diff.shape == (2, 2)
    assert np.allclose(diff, np.array([[0.2, 0.0], [0.2, 0.2]], dtype=np.float32), atol=1e-5)

def test_calculate_all_metrics_with_noisy():
    """Verify calculate_all_metrics includes relative error reduction when noisy array is passed."""
    orig = np.random.uniform(0.1, 0.9, (4, 64, 64)).astype(np.float32)
    noisy = orig + np.random.normal(0, 0.05, orig.shape).astype(np.float32)
    recon = orig + np.random.normal(0, 0.01, orig.shape).astype(np.float32)

    m = calculate_all_metrics(recon, orig, noisy=noisy)
    assert "mse" in m
    assert "noisy_mse" in m
    assert "relative_error_reduction" in m
    assert m["relative_error_reduction"] > 0.0
