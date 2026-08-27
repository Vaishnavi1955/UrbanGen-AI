import pytest
import torch
import numpy as np
from src.utils.metrics import calculate_mse, calculate_mae, calculate_psnr, calculate_ssim, calculate_all_metrics
from models.vae.train import compute_vae_loss

def test_metrics_identical_images():
    """Verify metrics on identical patches."""
    arr1 = np.ones((4, 64, 64), dtype=np.float32) * 0.5
    arr2 = np.ones((4, 64, 64), dtype=np.float32) * 0.5

    metrics = calculate_all_metrics(arr1, arr2)
    assert metrics["mse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["psnr"] >= 99.0
    assert pytest.approx(metrics["ssim"], 0.001) == 1.0

def test_metrics_different_images():
    """Verify metrics calculation on different patches."""
    arr1 = np.zeros((4, 64, 64), dtype=np.float32)
    arr2 = np.ones((4, 64, 64), dtype=np.float32)

    metrics = calculate_all_metrics(arr1, arr2)
    assert metrics["mse"] == 1.0
    assert metrics["mae"] == 1.0
    assert metrics["psnr"] == 0.0

def test_vae_loss_calculation():
    """Verify VAE loss returns total, reconstruction, and KL components."""
    x = torch.rand(4, 4, 64, 64)
    recon = torch.rand(4, 4, 64, 64)
    mu = torch.randn(4, 256)
    logvar = torch.randn(4, 256)

    total_loss, recon_loss, kl_loss = compute_vae_loss(recon, x, mu, logvar, beta=0.001)
    assert total_loss.item() > 0.0
    assert recon_loss.item() > 0.0
    assert kl_loss.item() >= 0.0
    assert pytest.approx(total_loss.item(), rel=1e-3) == (recon_loss.item() + 0.001 * kl_loss.item())
