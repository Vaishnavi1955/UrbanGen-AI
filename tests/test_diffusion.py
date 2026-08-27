import pytest
import torch
import numpy as np
from models.diffusion.model import LatentDiffusionMLP
from models.diffusion.visualizer import generate_diffusion_candidates
from models.vae.model import ConvVAE

def test_latent_diffusion_shapes():
    """Verify Latent Diffusion model forward pass and reverse sampling."""
    model = LatentDiffusionMLP(latent_dim=256, hidden_dim=512, timesteps=10)
    z_noisy = torch.randn(2, 256)
    t = torch.tensor([2, 5])
    
    pred_noise = model(z_noisy, t)
    assert pred_noise.shape == (2, 256)

    sampled = model.sample_latent(n_samples=3, device=torch.device("cpu"))
    assert sampled.shape == (3, 256)

def test_generate_diffusion_candidates():
    """Verify end-to-end diffusion spatial candidate generation with VAE decoder."""
    diff_model = LatentDiffusionMLP(latent_dim=256, hidden_dim=512, timesteps=5)
    vae_model = ConvVAE(in_channels=4, latent_dim=256)
    
    cands = generate_diffusion_candidates(diff_model, vae_model, n_candidates=2, seed=42, device="cpu")
    assert len(cands) == 2
    assert "patch_data" in cands[0]
    assert cands[0]["patch_data"].shape == (4, 64, 64)
    assert "rgb_composite" in cands[0]
    assert "latent_vector" in cands[0]
    assert cands[0]["latent_norm"] > 0
