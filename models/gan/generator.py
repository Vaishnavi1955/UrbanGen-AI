import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Union

from models.gan.model import SpatialGenerator
from src.utils.config import get_project_root, load_model_config

def load_spatial_gan(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None
) -> SpatialGenerator:
    """Loads Spatial Layout GAN Generator."""
    root = get_project_root()
    cfg = load_model_config()["gan"]

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SpatialGenerator(
        latent_dim=cfg["latent_dim"],
        out_channels=cfg["output_channels"],
        ngf=cfg["feature_maps_g"]
    ).to(device)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        if isinstance(ckpt, dict) and "generator_state_dict" in ckpt:
            model.load_state_dict(ckpt["generator_state_dict"])
        else:
            model.load_state_dict(ckpt)

    model.eval()
    return model

def synthesize_urban_layout(
    model: SpatialGenerator,
    latent_vector: Union[np.ndarray, torch.Tensor],
    device: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """
    Synthesizes structural urban layout maps from a 256-D latent vector.
    Returns:
    - road_network: (64, 64)
    - building_footprints: (64, 64)
    - green_parks: (64, 64)
    - blue_water: (64, 64)
    - composite_rgb: (64, 64, 3)
    """
    if device is None:
        device = next(model.parameters()).device

    if isinstance(latent_vector, np.ndarray):
        z_tensor = torch.from_numpy(latent_vector).float().to(device)
    else:
        z_tensor = latent_vector.float().to(device)

    if z_tensor.ndim == 1:
        z_tensor = z_tensor.unsqueeze(0)

    model.eval()
    with torch.no_grad():
        out = model(z_tensor).squeeze(0).cpu().numpy()  # (4, 64, 64)

    roads = out[0]
    buildings = out[1]
    green = out[2]
    water = out[3]

    # Create composite planning visualization:
    # Red = Buildings, Green = Parks, Blue = Water, Gray/White = Roads
    r = np.clip(buildings * 0.9 + roads * 0.4, 0.0, 1.0)
    g = np.clip(green * 0.9 + roads * 0.4, 0.0, 1.0)
    b = np.clip(water * 0.9 + roads * 0.4, 0.0, 1.0)
    composite = np.stack([r, g, b], axis=-1)

    return {
        "raw_tensor": out,
        "roads": roads,
        "buildings": buildings,
        "green_parks": green,
        "blue_water": water,
        "composite_map": composite,
    }
