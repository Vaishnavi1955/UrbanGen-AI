import os
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.vae.model import ConvVAE
from models.vae.dataset import VAEHLSDataset
from src.utils.config import get_project_root, load_model_config
from src.data.patch_extractor import discover_available_patches


def compute_vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 0.001
) -> tuple:
    """
    Computes VAE loss:
    Reconstruction: MSE
    KL divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    Total: reconstruction + beta * KL
    """
    batch_size = x.size(0)
    # MSE reconstruction loss
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction="mean")
    
    # KL Divergence normalized by batch size
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / (batch_size * 64 * 64 * 4)
    total_loss = recon_loss + (beta * kl_loss)

    return total_loss, recon_loss, kl_loss

def train_vae(
    train_files: Optional[List[Path]] = None,
    val_files: Optional[List[Path]] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    beta: Optional[float] = None,
    patience: Optional[int] = None,
    device: Optional[str] = None
) -> Dict[str, Any]:
    """
    Trains the Convolutional VAE on real HLS satellite patches.
    """
    root = get_project_root()
    cfg = load_model_config()["vae"]

    epochs = epochs or cfg["epochs"]
    batch_size = batch_size or cfg["batch_size"]
    lr = lr or cfg["learning_rate"]
    beta = beta if beta is not None else cfg["beta"]
    patience = patience or cfg["early_stopping_patience"]
    latent_dim = cfg["latent_dim"]

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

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

    print(f"Initializing VAE training on device: {device}")
    print(f"Found {len(train_files)} training patches, {len(val_files) if val_files else 0} validation patches.")

    train_ds = VAEHLSDataset(train_files, is_train=True)
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, drop_last=(len(train_ds) > batch_size))

    val_loader = None
    if val_files and len(val_files) > 0:
        val_ds = VAEHLSDataset(val_files, is_train=False)
        val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)

    model = ConvVAE(in_channels=4, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    checkpoint_dir = root / cfg["checkpoint_dir"]
    results_dir = root / cfg["results_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "val_loss": [],
        "recon_loss": [],
        "kl_loss": [],
        "best_epoch": 0,
        "best_val_loss": float("inf")
    }

    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_total = 0.0
        running_recon = 0.0
        running_kl = 0.0
        start_t = time.time()

        for _, clean, _ in train_loader:
            clean = clean.to(device)
            optimizer.zero_grad()
            
            recon, mu, logvar = model(clean)
            total_loss, recon_l, kl_l = compute_vae_loss(recon, clean, mu, logvar, beta=beta)
            
            total_loss.backward()
            optimizer.step()

            bs = clean.size(0)
            running_total += total_loss.item() * bs
            running_recon += recon_l.item() * bs
            running_kl += kl_l.item() * bs

        epoch_train_loss = running_total / len(train_ds)
        epoch_recon_loss = running_recon / len(train_ds)
        epoch_kl_loss = running_kl / len(train_ds)

        history["train_loss"].append(epoch_train_loss)
        history["recon_loss"].append(epoch_recon_loss)
        history["kl_loss"].append(epoch_kl_loss)

        # Validation evaluation
        if val_loader:
            model.eval()
            val_running = 0.0
            with torch.no_grad():
                for _, clean, _ in val_loader:
                    clean = clean.to(device)
                    recon, mu, logvar = model(clean)
                    val_t_loss, _, _ = compute_vae_loss(recon, clean, mu, logvar, beta=beta)
                    val_running += val_t_loss.item() * clean.size(0)

            epoch_val_loss = val_running / len(val_ds)
            history["val_loss"].append(epoch_val_loss)
            eval_metric = epoch_val_loss
        else:
            eval_metric = epoch_train_loss
            history["val_loss"].append(epoch_train_loss)

        elapsed = time.time() - start_t
        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Total Loss: {epoch_train_loss:.6f} | "
              f"Recon: {epoch_recon_loss:.6f} | KL: {epoch_kl_loss:.6f} | "
              f"Val Loss: {history['val_loss'][-1]:.6f} | Time: {elapsed:.2f}s")

        # Early stopping & checkpointing
        if eval_metric < best_val_loss:
            best_val_loss = eval_metric
            history["best_val_loss"] = best_val_loss
            history["best_epoch"] = epoch
            epochs_no_improve = 0
            best_model_path = checkpoint_dir / "best_vae.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": best_val_loss,
                "config": cfg,
            }, best_model_path)
            print(f"  -> Saved best VAE checkpoint to {best_model_path.name}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                break

    # Save training history JSON
    history_path = results_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved VAE training history to {history_path}")

    return {
        "status": "success",
        "best_epoch": history["best_epoch"],
        "best_loss": history["best_val_loss"],
        "history": history
    }
