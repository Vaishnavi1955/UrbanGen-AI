import pytest
import torch
from models.vae.model import ConvVAE
from models.vae.generate import sample_latent, generate_candidates

def test_vae_shape():
    """Verify VAE forward pass: [2, 4, 64, 64] -> recon [2, 4, 64, 64], mu [2, 256], logvar [2, 256]."""
    model = ConvVAE(in_channels=4, latent_dim=256)
    x = torch.rand(2, 4, 64, 64)
    
    recon, mu, logvar = model(x)
    assert recon.shape == (2, 4, 64, 64), f"Expected recon (2, 4, 64, 64), got {recon.shape}"
    assert mu.shape == (2, 256), f"Expected mu (2, 256), got {mu.shape}"
    assert logvar.shape == (2, 256), f"Expected logvar (2, 256), got {logvar.shape}"
    assert recon.min() >= 0.0 and recon.max() <= 1.0, "VAE output must be bounded in [0, 1]"

def test_vae_reparameterization():
    """Verify reparameterization stochastic behavior during training vs deterministic in eval."""
    model = ConvVAE(in_channels=4, latent_dim=256)
    mu = torch.zeros(2, 256)
    logvar = torch.zeros(2, 256)

    # In eval mode: z == mu
    model.eval()
    z_eval = model.reparameterize(mu, logvar)
    assert torch.equal(z_eval, mu), "In eval mode, reparameterize should return mu"

    # In train mode: z is stochastic
    model.train()
    z_train1 = model.reparameterize(mu, logvar)
    z_train2 = model.reparameterize(mu, logvar)
    assert not torch.equal(z_train1, z_train2), "In train mode, reparameterize should generate stochastic samples"

def test_vae_candidate_generation():
    """Verify candidate generation function."""
    model = ConvVAE(in_channels=4, latent_dim=256)
    candidates = generate_candidates(model, n_candidates=5, seed=42)
    assert len(candidates) == 5
    for c in candidates:
        assert c["data"].shape == (4, 64, 64)
        assert c["latent_vector"].shape == (256,)
        assert "latent_norm" in c
        assert "stats" in c
        assert "mean" in c["stats"]
