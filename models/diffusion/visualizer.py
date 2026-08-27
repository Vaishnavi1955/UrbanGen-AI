import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

from models.diffusion.model import LatentDiffusionMLP
from models.vae.model import ConvVAE
from src.utils.config import get_project_root, load_model_config
from src.data.hls_loader import extract_rgb_bands

def load_latent_diffusion_model(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None
) -> LatentDiffusionMLP:
    """Loads the Latent Diffusion DDPM model."""
    root = get_project_root()
    cfg = load_model_config().get("diffusion", {})
    timesteps = cfg.get("timesteps", 50)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = LatentDiffusionMLP(latent_dim=256, hidden_dim=512, timesteps=timesteps).to(device)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt)

    model.eval()
    return model

def generate_diffusion_candidates(
    diffusion_model: LatentDiffusionMLP,
    vae_model: ConvVAE,
    n_candidates: int = 5,
    seed: Optional[int] = None,
    device: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Generates 'Diffusion Generated Spatial Candidates' using latent reverse diffusion + VAE Decoder.
    Returns structured list with latent vector provenance, latent norm, and RGB composites.
    """
    if device is None:
        device = next(diffusion_model.parameters()).device

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    diffusion_model.eval()
    vae_model.eval()

    with torch.no_grad():
        # Step 1: Sample latent vectors via reverse diffusion
        z_sampled = diffusion_model.sample_latent(n_candidates, device=device)  # [n, 256]
        # Step 2: Decode into spatial 4-band patches via VAE decoder
        spatial_patches = vae_model.decode(z_sampled)  # [n, 4, 64, 64]

    z_np = z_sampled.cpu().numpy()
    patches_np = spatial_patches.cpu().numpy()

    candidates = []
    for i in range(n_candidates):
        patch = patches_np[i]
        z_vec = z_np[i]
        latent_norm = float(np.linalg.norm(z_vec))

        # Calculate actual spectral metrics
        nir = patch[3]
        red = patch[2]
        ndvi_arr = (nir - red) / (nir + red + 1e-6)
        green_pct = float(np.mean(ndvi_arr > 0.25) * 100)

        cand = {
            "candidate_id": i + 1,
            "title": f"Diffusion Generated Spatial Candidate #{i+1} [MODEL OUTPUT]",
            "patch_data": patch,
            "rgb_composite": extract_rgb_bands(patch),
            "latent_vector": z_vec,
            "latent_norm": latent_norm,
            "provenance": {
                "model": "Latent Diffusion DDPM + ConvVAE Decoder",
                "latent_dim": 256,
                "timesteps": diffusion_model.timesteps,
                "seed": seed
            },
            "metrics": {
                "mean_reflectance": float(np.mean(patch)),
                "std_reflectance": float(np.std(patch)),
                "green_cover_pct": green_pct,
                "mean_ndvi": float(np.mean(ndvi_arr))
            }
        }
        candidates.append(cand)

    return candidates
