import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List, Dict, Union
from sklearn.decomposition import PCA
from pathlib import Path

def compute_pca_projection(
    latent_vectors: np.ndarray,
    n_components: int = 2
) -> np.ndarray:
    """Computes PCA projection for latent vectors."""
    latent_flat = latent_vectors.reshape(latent_vectors.shape[0], -1)
    pca = PCA(n_components=n_components)
    return pca.fit_transform(latent_flat)

def plot_latent_space_pca(
    latent_vectors: np.ndarray,
    labels: Optional[List[str]] = None,
    title: str = "UrbanGen AI — Latent Space PCA (2D)",
    save_path: Optional[Union[str, Path]] = None,
    figsize: tuple = (9, 7)
) -> plt.Figure:
    """
    Computes PCA on latent vectors and renders a 2D scatter plot.
    Points represent patches, colored by city or cluster label if provided.
    """
    latent_flat = latent_vectors.reshape(latent_vectors.shape[0], -1)
    
    pca = PCA(n_components=2)
    proj_2d = pca.fit_transform(latent_flat)
    var_exp = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=figsize, facecolor="#0e1117")
    ax.set_facecolor("#161b22")

    if labels is not None and len(labels) == len(proj_2d):
        unique_labels = sorted(list(set(labels)))
        cmap = plt.cm.get_cmap("tab10", len(unique_labels))
        for idx, lbl in enumerate(unique_labels):
            mask = [l == lbl for l in labels]
            ax.scatter(
                proj_2d[mask, 0],
                proj_2d[mask, 1],
                label=lbl,
                color=cmap(idx),
                alpha=0.8,
                edgecolors="none",
                s=40
            )
        legend = ax.legend(frameon=True, facecolor="#0e1117", edgecolor="#30363d", labelcolor="white")
    else:
        scatter = ax.scatter(
            proj_2d[:, 0],
            proj_2d[:, 1],
            c=np.linalg.norm(proj_2d, axis=1),
            cmap="viridis",
            alpha=0.8,
            s=40
        )
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
        cbar.set_label("Latent Norm", color="white", fontsize=10)

    ax.set_title(title, color="white", fontsize=13, pad=12, fontweight="bold")
    ax.set_xlabel(f"Principal Component 1 ({var_exp[0]:.1f}% var)", color="#c9d1d9", fontsize=10)
    ax.set_ylabel(f"Principal Component 2 ({var_exp[1]:.1f}% var)", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    ax.grid(True, linestyle="--", alpha=0.2, color="#8b949e")

    for spine in ax.spines.values():
        spine.set_color("#30363d")

    fig.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, facecolor=fig.get_facecolor())

    return fig

def plot_latent_distribution(
    latent_vectors: np.ndarray,
    title: str = "Latent Variable Distribution",
    figsize: tuple = (8, 4)
) -> plt.Figure:
    """Plots histogram & density curve of latent dimensions."""
    flat_latents = latent_vectors.flatten()
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0e1117")
    ax.set_facecolor("#161b22")

    n, bins, patches = ax.hist(
        flat_latents,
        bins=60,
        density=True,
        color="#58a6ff",
        alpha=0.6,
        edgecolor="#1f6feb"
    )

    # Standard normal reference curve
    x_axis = np.linspace(-4, 4, 200)
    ref_norm = 1.0 / np.sqrt(2 * np.pi) * np.exp(-0.5 * x_axis ** 2)
    ax.plot(x_axis, ref_norm, color="#f78166", linestyle="--", linewidth=1.8, label="Standard Normal N(0,1)")

    ax.set_title(title, color="white", fontsize=12, pad=10, fontweight="bold")
    ax.set_xlabel("Latent Value", color="#c9d1d9", fontsize=10)
    ax.set_ylabel("Density", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    ax.grid(True, linestyle="--", alpha=0.2, color="#8b949e")
    ax.legend(frameon=True, facecolor="#0e1117", edgecolor="#30363d", labelcolor="white")

    for spine in ax.spines.values():
        spine.set_color("#30363d")

    fig.tight_layout()
    return fig
