import pytest
import torch
import numpy as np
from models.gan.model import SpatialGenerator, SpatialDiscriminator
from models.gan.generator import synthesize_urban_layout

def test_spatial_gan_shapes():
    """Verify Generator and Discriminator forward pass shapes."""
    gen = SpatialGenerator(latent_dim=256, out_channels=4, ngf=32)
    disc = SpatialDiscriminator(in_channels=4, ndf=32)
    
    z = torch.randn(2, 256)
    fake_layouts = gen(z)
    assert fake_layouts.shape == (2, 4, 64, 64)
    assert fake_layouts.min() >= 0.0 and fake_layouts.max() <= 1.0

    validity = disc(fake_layouts)
    assert validity.shape == (2,)

def test_synthesize_urban_layout():
    """Verify full layout synthesis pipeline."""
    gen = SpatialGenerator(latent_dim=256, out_channels=4, ngf=32)
    z_vec = np.random.randn(256).astype(np.float32)
    result = synthesize_urban_layout(gen, z_vec)

    assert result["roads"].shape == (64, 64)
    assert result["buildings"].shape == (64, 64)
    assert result["green_parks"].shape == (64, 64)
    assert result["blue_water"].shape == (64, 64)
    assert result["composite_map"].shape == (64, 64, 3)
