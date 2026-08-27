import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, Tuple, Dict
from src.data.hls_loader import extract_rgb_bands, extract_single_band, BAND_NAMES

def plot_rgb_composite(
    hls_array: np.ndarray,
    title: str = "NASA HLS True Color (B4/B3/B2)",
    figsize: Tuple[int, int] = (6, 6)
) -> plt.Figure:
    """Creates a clean Matplotlib figure of the RGB true color composite."""
    rgb = extract_rgb_bands(hls_array)
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0e1117")
    ax.imshow(rgb)
    ax.set_title(title, color="white", fontsize=12, pad=10)
    ax.axis("off")
    fig.tight_layout()
    return fig

def plot_multiband_grid(
    hls_array: np.ndarray,
    figsize: Tuple[int, int] = (12, 3)
) -> plt.Figure:
    """Plots B2 (Blue), B3 (Green), B4 (Red), B8 (NIR) side-by-side in a modern GIS theme."""
    fig, axes = plt.subplots(1, 4, figsize=figsize, facecolor="#0e1117")
    
    colormaps = {
        "B2": "Blues_r",
        "B3": "Greens_r",
        "B4": "Reds_r",
        "B8": "viridis"
    }
    descriptions = {
        "B2": "Blue (0.490 µm)",
        "B3": "Green (0.560 µm)",
        "B4": "Red (0.665 µm)",
        "B8": "NIR (0.842 µm)"
    }
    
    for idx, band in enumerate(BAND_NAMES):
        ax = axes[idx]
        if idx < hls_array.shape[0]:
            band_data = hls_array[idx]
            im = ax.imshow(band_data, cmap=colormaps.get(band, "gray"), vmin=0.0, vmax=1.0)
            ax.set_title(f"{band}\n{descriptions[band]}", color="white", fontsize=10)
        else:
            ax.text(0.5, 0.5, "Band N/A", color="gray", ha="center", va="center")
        ax.axis("off")
        
    fig.tight_layout()
    return fig

def plot_reconstruction_triptych(
    original: np.ndarray,
    noisy: np.ndarray,
    reconstructed: np.ndarray,
    metrics: Optional[Dict[str, float]] = None,
    figsize: Tuple[int, int] = (12, 4)
) -> plt.Figure:
    """Plots Original vs Noisy vs Reconstructed side-by-side in true-color RGB."""
    orig_rgb = extract_rgb_bands(original)
    noisy_rgb = extract_rgb_bands(noisy)
    recon_rgb = extract_rgb_bands(reconstructed)

    fig, axes = plt.subplots(1, 3, figsize=figsize, facecolor="#0e1117")
    
    axes[0].imshow(orig_rgb)
    axes[0].set_title("Original HLS [REAL DATA]", color="#4CAF50", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(noisy_rgb)
    axes[1].set_title("Noisy Input (Gaussian σ=0.05)", color="#FF9800", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(recon_rgb)
    axes[2].set_title("Reconstructed [MODEL OUTPUT]", color="#2196F3", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    if metrics:
        metric_str = f"MSE: {metrics.get('mse', 0.0):.5f} | PSNR: {metrics.get('psnr', 0.0):.2f} dB | SSIM: {metrics.get('ssim', 0.0):.4f}"
        fig.suptitle(metric_str, color="#E0E0E0", fontsize=11, y=1.02)

    fig.tight_layout()
    return fig

def plot_autoencoder_quadtriptych(
    original: np.ndarray,
    noisy: np.ndarray,
    reconstructed: np.ndarray,
    noise_sigma: float = 0.05,
    metrics: Optional[Dict[str, float]] = None,
    figsize: Tuple[int, int] = (14, 3.8),
    **kwargs
) -> plt.Figure:
    """
    Renders 4 panels:
    1. Original HLS [REAL DATA]
    2. Noisy Input (with explicit Gaussian sigma)
    3. Reconstructed [MODEL OUTPUT]
    4. Difference Map (abs(orig - recon))
    """
    if "sigma" in kwargs:
        noise_sigma = kwargs["sigma"]
    orig_rgb = extract_rgb_bands(original)
    noisy_rgb = extract_rgb_bands(noisy)
    recon_rgb = extract_rgb_bands(reconstructed)
    
    # Calculate difference map on RGB composite
    diff_rgb = np.abs(orig_rgb - recon_rgb)
    diff_scalar = np.mean(diff_rgb, axis=-1)

    fig, axes = plt.subplots(1, 4, figsize=figsize, facecolor="#0e1117")

    axes[0].imshow(orig_rgb)
    axes[0].set_title("1. Original HLS\n[REAL DATA]", color="#4CAF50", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(noisy_rgb)
    axes[1].set_title(f"2. Noisy Input\n(Gaussian σ={noise_sigma:.2f})", color="#FF9800", fontsize=10)
    axes[1].axis("off")

    axes[2].imshow(recon_rgb)
    axes[2].set_title("3. Reconstructed\n[MODEL OUTPUT]", color="#2196F3", fontsize=10)
    axes[2].axis("off")

    im_diff = axes[3].imshow(diff_scalar, cmap="magma", vmin=0.0, vmax=max(0.1, float(np.max(diff_scalar))))
    axes[3].set_title("4. Difference Map\n|Orig - Recon|", color="#E91E63", fontsize=10)
    axes[3].axis("off")

    cbar = fig.colorbar(im_diff, ax=axes[3], fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')

    if metrics:
        rel_red = metrics.get("relative_error_reduction", 0.0) * 100
        metric_str = (
            f"Noisy MSE: {metrics.get('noisy_mse', 0.0):.5f} | "
            f"Recon MSE: {metrics.get('mse', 0.0):.5f} | "
            f"Relative Error Reduction: {rel_red:.1f}% | "
            f"PSNR: {metrics.get('psnr', 0.0):.2f} dB | SSIM: {metrics.get('ssim', 0.0):.4f}"
        )
        fig.suptitle(metric_str, color="#E0E0E0", fontsize=11, y=1.03)

    fig.tight_layout()
    return fig
