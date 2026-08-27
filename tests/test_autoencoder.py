import pytest
import torch
from models.autoencoder.model import ConvAutoencoder

def test_autoencoder_shape():
    """Verify Autoencoder forward pass shape [2, 4, 64, 64] -> [2, 4, 64, 64] and latent [2, 128, 8, 8]."""
    model = ConvAutoencoder(in_channels=4)
    model.eval()
    
    x = torch.rand(2, 4, 64, 64)
    with torch.no_grad():
        recon, latent = model(x)
        
    assert recon.shape == (2, 4, 64, 64), f"Expected (2, 4, 64, 64), got {recon.shape}"
    assert latent.shape == (2, 128, 8, 8), f"Expected (2, 128, 8, 8), got {latent.shape}"
    assert recon.min() >= 0.0 and recon.max() <= 1.0, "Sigmoid output must be bounded in [0, 1]"

def test_autoencoder_single_sample():
    """Verify single batch shape."""
    model = ConvAutoencoder(in_channels=4)
    model.eval()
    x = torch.rand(1, 4, 64, 64)
    with torch.no_grad():
        recon, latent = model(x)
    assert recon.shape == (1, 4, 64, 64)
    assert latent.shape == (1, 128, 8, 8)
