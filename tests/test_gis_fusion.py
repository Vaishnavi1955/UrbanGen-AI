import pytest
import numpy as np
from src.data.gis_fusion import create_fused_gis_tensor, parse_fused_layers

def test_gis_fusion_shape():
    """Verify 8-channel GIS fusion tensor generation and parsing."""
    hls_4band = np.random.uniform(0.0, 1.0, (4, 64, 64)).astype(np.float32)
    fused = create_fused_gis_tensor(hls_4band)

    assert fused.shape == (8, 64, 64), f"Expected (8, 64, 64), got {fused.shape}"
    assert fused.min() >= 0.0 and fused.max() <= 1.0, "Fused tensor must be normalized to [0, 1]"

    layers = parse_fused_layers(fused)
    assert "hls_rgb" in layers
    assert layers["hls_rgb"].shape == (64, 64, 3)
    assert "worldcover_lulc" in layers
    assert "osm_infrastructure" in layers
    assert "srtm_elevation" in layers
    assert "worldpop_density" in layers
