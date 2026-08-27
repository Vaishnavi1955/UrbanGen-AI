from pathlib import Path
from typing import Union, Tuple, Optional, Dict, Any
import numpy as np
import torch

from models.autoencoder.model import ConvAutoencoder
from src.utils.config import get_project_root, load_model_config
from src.preprocessing.normalization import normalize_hls_reflectance
from src.preprocessing.noise import add_gaussian_noise
from src.utils.metrics import calculate_all_metrics

def load_trained_autoencoder(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None
) -> Tuple[ConvAutoencoder, Dict[str, Any]]:
    """Loads a trained Autoencoder model from checkpoint."""
    root = get_project_root()
    if checkpoint_path is None:
        cfg = load_model_config()["autoencoder"]
        checkpoint_path = root / cfg["checkpoint_dir"] / "best_autoencoder.pt"

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Autoencoder checkpoint not found at: {checkpoint_path}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ConvAutoencoder(in_channels=4).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    meta = {}
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        meta = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model, meta

def reconstruct_patch(
    model: ConvAutoencoder,
    patch: Union[np.ndarray, torch.Tensor],
    noise_std: float = 0.05,
    device: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Runs reconstruction inference on a single 4-band patch (4, 64, 64).
    Gaussian noise_std is explicitly documented and applied in memory.
    Returns: (clean_arr, noisy_arr, recon_arr, metrics_dict)
    """
    if device is None:
        device = next(model.parameters()).device

    if isinstance(patch, np.ndarray):
        clean_arr = patch.astype(np.float32)
    else:
        clean_arr = patch.cpu().numpy()

    clean_arr = normalize_hls_reflectance(clean_arr)

    if noise_std > 0.0:
        noisy_arr = add_gaussian_noise(clean_arr, noise_std=noise_std)
    else:
        noisy_arr = clean_arr.copy()

    tensor_in = torch.from_numpy(noisy_arr).unsqueeze(0).float().to(device)
    model.eval()
    with torch.no_grad():
        recon_tensor, latent_tensor = model(tensor_in)

    recon_arr = recon_tensor.squeeze(0).cpu().numpy()
    metrics = calculate_all_metrics(recon_arr, clean_arr, noisy=noisy_arr)
    metrics["noise_sigma"] = noise_std

    return clean_arr, noisy_arr, recon_arr, metrics
