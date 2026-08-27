import os
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.autoencoder.model import ConvAutoencoder
from models.autoencoder.dataset import HLSPatchDataset
from src.utils.config import get_project_root, load_model_config
from src.utils.metrics import calculate_mse, calculate_mae, calculate_psnr, calculate_ssim
from src.data.patch_extractor import discover_available_patches

def train_autoencoder(
    train_files: Optional[List[Path]] = None,
    val_files: Optional[List[Path]] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    patience: Optional[int] = None,
    device: Optional[str] = None
) -> Dict[str, Any]:
    """
    Trains the Convolutional Denoising Autoencoder using real HLS satellite patches.
    """
    root = get_project_root()
    cfg = load_model_config()["autoencoder"]

    epochs = epochs or cfg["epochs"]
    batch_size = batch_size or cfg["batch_size"]
    lr = lr or cfg["learning_rate"]
    patience = patience or cfg["early_stopping_patience"]
    noise_std = cfg["noise_std"]

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Discover data if not explicitly provided
    if train_files is None or len(train_files) == 0:
        discovered = discover_available_patches(root / "data")
        train_files = discovered.get("train", [])
        val_files = discovered.get("validation", [])
        if len(train_files) == 0 and len(discovered.get("all_patches", [])) > 0:
            all_f = discovered["all_patches"]
            split_idx = int(0.8 * len(all_f))
            train_files = all_f[:split_idx]
            val_files = all_f[split_idx:]

    if not train_files:
        print("\n" + "=" * 60)
        print("REAL HLS DATA REQUIRED")
        print("No real HLS patches found in data/patches/ or data/raw/hls/.")
        print("Please place real NASA HLS satellite data into the data directory.")
        print("=" * 60 + "\n")
        return {"status": "error", "message": "REAL HLS DATA REQUIRED: No training patches found."}

    print(f"Initializing Autoencoder training on device: {device}")
    print(f"Found {len(train_files)} training patches, {len(val_files) if val_files else 0} validation patches.")

    train_ds = HLSPatchDataset(train_files, noise_std=noise_std, is_train=True)
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, drop_last=(len(train_ds) > batch_size))

    val_loader = None
    if val_files and len(val_files) > 0:
        val_ds = HLSPatchDataset(val_files, noise_std=0.0, is_train=False)
        val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)

    model = ConvAutoencoder(in_channels=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    checkpoint_dir = root / cfg["checkpoint_dir"]
    results_dir = root / cfg["results_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_mae": [],
        "val_psnr": [],
        "val_ssim": [],
        "best_epoch": 0,
        "best_val_loss": float("inf")
    }

    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        start_t = time.time()

        for noisy, clean, _ in train_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)

            optimizer.zero_grad()
            recon, _ = model(noisy)
            loss = criterion(recon, clean)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * noisy.size(0)

        epoch_train_loss = running_loss / len(train_ds)
        history["train_loss"].append(epoch_train_loss)

        # Validation evaluation
        if val_loader:
            model.eval()
            val_loss = 0.0
            preds, targets = [], []
            with torch.no_grad():
                for noisy, clean, _ in val_loader:
                    noisy = noisy.to(device)
                    clean = clean.to(device)
                    recon, _ = model(noisy)
                    loss = criterion(recon, clean)
                    val_loss += loss.item() * noisy.size(0)
                    preds.append(recon.cpu())
                    targets.append(clean.cpu())

            epoch_val_loss = val_loss / len(val_ds)
            all_preds = torch.cat(preds, dim=0).numpy()
            all_targets = torch.cat(targets, dim=0).numpy()

            val_mae = calculate_mae(all_preds, all_targets)
            val_psnr = calculate_psnr(all_preds, all_targets)
            val_ssim = calculate_ssim(all_preds, all_targets)

            history["val_loss"].append(epoch_val_loss)
            history["val_mae"].append(val_mae)
            history["val_psnr"].append(val_psnr)
            history["val_ssim"].append(val_ssim)

            eval_metric = epoch_val_loss
        else:
            eval_metric = epoch_train_loss
            history["val_loss"].append(epoch_train_loss)

        elapsed = time.time() - start_t
        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {epoch_train_loss:.6f} | "
              f"Val Loss: {history['val_loss'][-1]:.6f} | "
              f"Time: {elapsed:.2f}s")

        # Check early stopping & save best model
        if eval_metric < best_val_loss:
            best_val_loss = eval_metric
            history["best_val_loss"] = best_val_loss
            history["best_epoch"] = epoch
            epochs_no_improve = 0
            best_model_path = checkpoint_dir / "best_autoencoder.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": best_val_loss,
                "config": cfg,
            }, best_model_path)
            print(f"  -> Saved best model checkpoint to {best_model_path.name}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                break

    # Save training history JSON
    history_path = results_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {history_path}")

    return {
        "status": "success",
        "best_epoch": history["best_epoch"],
        "best_loss": history["best_val_loss"],
        "history": history
    }
