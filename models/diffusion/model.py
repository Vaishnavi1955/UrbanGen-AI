import torch
import torch.nn as nn
import math
from typing import Tuple, Dict, Any, Optional

class LatentDiffusionMLP(nn.Module):
    """
    Denoising Diffusion Probabilistic Model (DDPM) in 256-D VAE Latent Space.
    Architecture:
    Sample noise z_T ~ N(0, I) [B, 256] -> Denoising steps -> Learned latent z_0 -> VAE Decoder -> Spatial Candidate
    """
    def __init__(self, latent_dim: int = 256, hidden_dim: int = 512, timesteps: int = 50):
        super(LatentDiffusionMLP, self).__init__()
        self.latent_dim = latent_dim
        self.timesteps = timesteps

        # Sinusoidal time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(128, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Latent projection & residual blocks
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.out_proj = nn.Linear(hidden_dim, latent_dim)

        # Variance schedule
        betas = torch.linspace(0.0001, 0.02, timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

    def get_time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = 64
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None].float() * emb[None, :]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    def forward(self, z_noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(self.get_time_embedding(t))
        h = self.in_proj(z_noisy) + t_emb
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out_proj(h)

    def sample_latent(self, n_samples: int, device: torch.device) -> torch.Tensor:
        """Runs reverse diffusion loop from pure Gaussian noise to clean latent vector."""
        z = torch.randn(n_samples, self.latent_dim, device=device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((n_samples,), i, device=device, dtype=torch.long)
            pred_noise = self.forward(z, t)
            
            alpha = self.alphas[i]
            alpha_hat = self.alphas_cumprod[i]
            beta = self.betas[i]

            if i > 0:
                noise = torch.randn_like(z)
            else:
                noise = 0

            z = (1 / torch.sqrt(alpha)) * (z - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * pred_noise) + torch.sqrt(beta) * noise

        return z
