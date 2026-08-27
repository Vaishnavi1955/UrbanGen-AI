import torch
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional, Union

from models.vae.model import ConvVAE
from src.utils.config import get_project_root, load_model_config

def load_trained_vae(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None
) -> Tuple[ConvVAE, Dict[str, Any]]:
    """Loads a trained VAE model from checkpoint."""
    root = get_project_root()
    if checkpoint_path is None:
        cfg = load_model_config()["vae"]
        checkpoint_path = root / cfg["checkpoint_dir"] / "best_vae.pt"

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"VAE checkpoint not found at: {checkpoint_path}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = load_model_config()["vae"]
    model = ConvVAE(in_channels=4, latent_dim=cfg["latent_dim"]).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    meta = {}
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        meta = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model, meta

def sample_latent(
    n_samples: int,
    latent_dim: int = 256,
    seed: Optional[int] = None,
    device: Optional[str] = None
) -> torch.Tensor:
    """
    Samples z ~ N(0, I) from standard normal distribution.
    Returns tensor [n_samples, latent_dim].
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if seed is not None:
        torch.manual_seed(seed)

    return torch.randn(n_samples, latent_dim, device=device)

from src.data.hls_loader import extract_rgb_bands

def generate_candidates(
    model: ConvVAE,
    n_candidates: int = 5,
    seed: Optional[int] = None,
    device: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Generates 'VAE Generated Spatial Candidates' from sampled latent representations.
    Returns list of dictionaries containing:
    - candidate_id: int
    - data: np.ndarray (4, 64, 64)
    - latent_vector: np.ndarray (256,)
    - latent_norm: float
    - stats: Dict of channel stats
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    with torch.no_grad():
        z = sample_latent(n_candidates, latent_dim=model.latent_dim, seed=seed, device=device)
        generated_tensors = model.decode(z)

    candidates = []
    z_np = z.cpu().numpy()
    gen_np = generated_tensors.cpu().numpy()

    for i in range(n_candidates):
        patch = gen_np[i]  # (4, 64, 64)
        latent_vec = z_np[i]
        norm_val = float(np.linalg.norm(latent_vec))

        cand = {
            "candidate_id": i + 1,
            "title": f"VAE Generated Spatial Candidate #{i+1} [MODEL OUTPUT]",
            "data": patch,
            "rgb_composite": extract_rgb_bands(patch),
            "latent_vector": latent_vec,
            "latent_norm": norm_val,
            "mean_reflectance": float(np.mean(patch)),
            "stats": {
                "mean": float(np.mean(patch)),
                "std": float(np.std(patch)),
                "min": float(np.min(patch)),
                "max": float(np.max(patch)),
                "nir_mean": float(np.mean(patch[3])),
                "ndvi_proxy": float((np.mean(patch[3]) - np.mean(patch[2])) / (np.mean(patch[3]) + np.mean(patch[2]) + 1e-6))
            }
        }
        candidates.append(cand)

    return candidates
