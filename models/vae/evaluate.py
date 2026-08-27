import json
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch
import numpy as np
from torch.utils.data import DataLoader

from models.vae.model import ConvVAE
from models.vae.dataset import VAEHLSDataset
from models.vae.train import compute_vae_loss
from src.utils.config import get_project_root, load_model_config
from src.data.patch_extractor import discover_available_patches

def evaluate_vae(
    checkpoint_path: Optional[Path] = None,
    test_files: Optional[List[Path]] = None,
    device: Optional[str] = None
) -> Dict[str, Any]:
    """
    Evaluates the trained VAE model on test patches:
    computes Reconstruction MSE, KL Divergence, and Total Loss.
    """
    root = get_project_root()
    cfg = load_model_config()["vae"]

    if checkpoint_path is None:
        checkpoint_path = root / cfg["checkpoint_dir"] / "best_vae.pt"

    if not Path(checkpoint_path).exists():
        print("\n" + "=" * 60)
        print("VAE checkpoint not found. Train the model first.")
        print(f"Expected at: {checkpoint_path}")
        print("=" * 60 + "\n")
        return {"status": "error", "message": "VAE checkpoint not found. Train the model first."}

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if test_files is None or len(test_files) == 0:
        discovered = discover_available_patches(root / "data")
        test_files = discovered.get("test", [])
        if not test_files:
            test_files = discovered.get("validation", [])
        if not test_files:
            test_files = discovered.get("all_patches", [])

    if not test_files:
        print("\n" + "=" * 60)
        print("REAL HLS DATA REQUIRED")
        print("No test patches found in data/patches/ or data/raw/hls/.")
        print("=" * 60 + "\n")
        return {"status": "error", "message": "REAL HLS DATA REQUIRED: No evaluation patches found."}

    model = ConvVAE(in_channels=4, latent_dim=cfg["latent_dim"]).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    test_ds = VAEHLSDataset(test_files, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    total_loss_sum, recon_loss_sum, kl_loss_sum = 0.0, 0.0, 0.0
    total_samples = 0

    with torch.no_grad():
        for _, clean, _ in test_loader:
            clean_dev = clean.to(device)
            recon, mu, logvar = model(clean_dev)
            t_loss, r_loss, k_loss = compute_vae_loss(recon, clean_dev, mu, logvar, beta=cfg["beta"])
            
            bs = clean.size(0)
            total_loss_sum += t_loss.item() * bs
            recon_loss_sum += r_loss.item() * bs
            kl_loss_sum += k_loss.item() * bs
            total_samples += bs

    metrics = {
        "reconstruction_loss_mse": recon_loss_sum / total_samples,
        "kl_divergence": kl_loss_sum / total_samples,
        "total_loss": total_loss_sum / total_samples,
        "beta": cfg["beta"]
    }

    print("\n" + "=" * 45)
    print("           VAE EVALUATION RESULTS")
    print("=" * 45)
    print(f"  Test Samples        : {total_samples}")
    print(f"  Reconstruction MSE  : {metrics['reconstruction_loss_mse']:.6f}")
    print(f"  KL Divergence       : {metrics['kl_divergence']:.6f}")
    print(f"  Total Loss (β=0.001): {metrics['total_loss']:.6f}")
    print("=" * 45 + "\n")

    results_dir = root / cfg["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return {
        "status": "success",
        "metrics": metrics,
        "sample_count": total_samples
    }
