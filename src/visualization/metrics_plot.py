import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional

def plot_training_history(
    history: Dict[str, List[float]],
    title: str = "Training and Validation Curves",
    figsize: tuple = (10, 4.5)
) -> plt.Figure:
    """Plots training and validation loss curves from a training history dict."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0e1117")
    ax.set_facecolor("#161b22")

    epochs = range(1, len(history.get("train_loss", [])) + 1)
    
    if "train_loss" in history:
        ax.plot(epochs, history["train_loss"], label="Train Loss", color="#58a6ff", linewidth=2.0)
    if "val_loss" in history:
        ax.plot(epochs, history["val_loss"], label="Val Loss", color="#3fb950", linewidth=2.0)
    if "recon_loss" in history:
        ax.plot(epochs, history["recon_loss"], label="Recon Loss", color="#d29922", linestyle=":", linewidth=1.5)
    if "kl_loss" in history:
        ax.plot(epochs, history["kl_loss"], label="KL Loss", color="#bc8cff", linestyle="--", linewidth=1.5)

    ax.set_title(title, color="white", fontsize=12, pad=10, fontweight="bold")
    ax.set_xlabel("Epoch", color="#c9d1d9", fontsize=10)
    ax.set_ylabel("Loss", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    ax.grid(True, linestyle="--", alpha=0.2, color="#8b949e")
    ax.legend(frameon=True, facecolor="#0e1117", edgecolor="#30363d", labelcolor="white")

    for spine in ax.spines.values():
        spine.set_color("#30363d")

    fig.tight_layout()
    return fig
