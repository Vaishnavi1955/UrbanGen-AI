import json
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch
import numpy as np
from torch.utils.data import DataLoader

from models.autoencoder.model import ConvAutoencoder
from models.autoencoder.dataset import HLSPatchDataset
from src.utils.config import get_project_root, load_model_config
from src.utils.metrics import calculate_all_metrics
from src.data.patch_extractor import discover_available_patches
from src.visualization.satellite_plot import plot_reconstruction_triptych

def evaluate_autoencoder(
    checkpoint_path: Optional[Path] = None,
    test_files: Optional[List[Path]] = None,
    device: Optional[str] = None
) -> Dict[str, Any]:
    """
    Evaluates the Autoencoder model on test patches using MSE, MAE, PSNR, SSIM.
    """
    root = get_project_root()
    cfg = load_model_config()["autoencoder"]

    if checkpoint_path is None:
        checkpoint_path = root / cfg["checkpoint_dir"] / "best_autoencoder.pt"

    if not Path(checkpoint_path).exists():
        print("\n" + "=" * 60)
        print("Autoencoder checkpoint not found. Train the model first.")
        print(f"Expected at: {checkpoint_path}")
        print("=" * 60 + "\n")
        return {"status": "error", "message": "Autoencoder checkpoint not found. Train the model first."}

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

    # Load model
    model = ConvAutoencoder(in_channels=4).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    test_ds = HLSPatchDataset(test_files, noise_std=0.0, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    preds, targets, noisy_inputs = [], [], []
    with torch.no_grad():
        for _, clean, _ in test_loader:
            clean_dev = clean.to(device)
            recon, _ = model(clean_dev)
            preds.append(recon.cpu())
            targets.append(clean.cpu())

    all_preds = torch.cat(preds, dim=0).numpy()
    all_targets = torch.cat(targets, dim=0).numpy()

    metrics = calculate_all_metrics(all_preds, all_targets)

    print("\n" + "=" * 45)
    print("      AUTOENCODER EVALUATION RESULTS")
    print("=" * 45)
    print(f"  Test Samples : {len(all_preds)}")
    print(f"  MSE          : {metrics['mse']:.6f}")
    print(f"  MAE          : {metrics['mae']:.6f}")
    print(f"  PSNR         : {metrics['psnr']:.2f} dB")
    print(f"  SSIM         : {metrics['ssim']:.4f}")
    print("=" * 45 + "\n")

    # Save results to experiments
    results_dir = root / cfg["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return {
        "status": "success",
        "metrics": metrics,
        "sample_count": len(all_preds)
    }
