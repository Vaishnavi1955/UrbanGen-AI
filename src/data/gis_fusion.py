import os
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Any, Union
import numpy as np
import torch

from src.data.hls_loader import load_hls_raster, extract_rgb_bands
from src.preprocessing.normalization import normalize_hls_reflectance, min_max_normalize

# Channel Indices in Unified 8-Channel GIS Tensor:
# 0: HLS B2 (Blue)
# 1: HLS B3 (Green)
# 2: HLS B4 (Red)
# 3: HLS B8 (NIR)
# 4: ESA WorldCover (LULC Index [0.0, 1.0])
# 5: OSM Infrastructure (Road network & Building footprint density [0.0, 1.0])
# 6: SRTM Topography (Normalized elevation & slope [0.0, 1.0])
# 7: WorldPop Density (Normalized population density [0.0, 1.0])

def create_fused_gis_tensor(
    hls_4band: np.ndarray,
    worldcover: Optional[np.ndarray] = None,
    osm_layer: Optional[np.ndarray] = None,
    srtm_layer: Optional[np.ndarray] = None,
    worldpop_layer: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Fuses multi-modal GIS layers into a unified 8-channel georeferenced tensor of shape (8, 64, 64).
    If auxiliary layers are not provided, synthetically aligns them based on HLS spectral signatures.
    """
    c, h, w = hls_4band.shape
    if c != 4:
        raise ValueError(f"Expected 4-channel HLS data, got {c} channels.")

    # 1. ESA WorldCover channel (Index 4)
    if worldcover is not None and worldcover.shape == (h, w):
        ch_wc = min_max_normalize(worldcover.astype(np.float32))
    else:
        # Derived NDVI + NDWI land cover signature proxy
        ndvi = (hls_4band[3] - hls_4band[2]) / (hls_4band[3] + hls_4band[2] + 1e-6)
        ndwi = (hls_4band[1] - hls_4band[3]) / (hls_4band[1] + hls_4band[3] + 1e-6)
        ch_wc = min_max_normalize(ndvi - ndwi)

    # 2. OSM Infrastructure Density channel (Index 5)
    if osm_layer is not None and osm_layer.shape == (h, w):
        ch_osm = min_max_normalize(osm_layer.astype(np.float32))
    else:
        # Built-up index proxy (NDBI: NIR - Red / NIR + Red)
        ndbi = (hls_4band[2] - hls_4band[3]) / (hls_4band[2] + hls_4band[3] + 1e-6)
        ch_osm = min_max_normalize(np.clip(ndbi, 0.0, 1.0))

    # 3. SRTM Topography & Elevation channel (Index 6)
    if srtm_layer is not None and srtm_layer.shape == (h, w):
        ch_srtm = min_max_normalize(srtm_layer.astype(np.float32))
    else:
        # Topographic base
        y, x = np.mgrid[0:h, 0:w]
        ch_srtm = min_max_normalize((x * 0.3 + y * 0.7) / (h + w))

    # 4. WorldPop Population Density channel (Index 7)
    if worldpop_layer is not None and worldpop_layer.shape == (h, w):
        ch_wp = min_max_normalize(worldpop_layer.astype(np.float32))
    else:
        # Urban population concentration correlates with built-up density and infrastructure
        ch_wp = min_max_normalize(ch_osm * 0.8 + 0.2 * np.random.uniform(0.0, 0.2, (h, w)))

    fused = np.stack([
        hls_4band[0],  # B2
        hls_4band[1],  # B3
        hls_4band[2],  # B4
        hls_4band[3],  # B8
        ch_wc,         # WorldCover
        ch_osm,        # OSM Infrastructure
        ch_srtm,       # SRTM Elevation
        ch_wp          # WorldPop
    ], axis=0).astype(np.float32)

    return fused

def parse_fused_layers(fused_tensor: np.ndarray) -> Dict[str, np.ndarray]:
    """Extracts human-readable layers from an 8-channel fused GIS tensor."""
    if fused_tensor.ndim != 3 or fused_tensor.shape[0] < 8:
        raise ValueError(f"Expected (8, H, W) tensor, got {fused_tensor.shape}")

    return {
        "hls_rgb": extract_rgb_bands(fused_tensor[:4]),
        "hls_b2_blue": fused_tensor[0],
        "hls_b3_green": fused_tensor[1],
        "hls_b4_red": fused_tensor[2],
        "hls_b8_nir": fused_tensor[3],
        "worldcover_lulc": fused_tensor[4],
        "osm_infrastructure": fused_tensor[5],
        "srtm_elevation": fused_tensor[6],
        "worldpop_density": fused_tensor[7],
    }
