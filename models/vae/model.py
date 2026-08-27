import torch
import torch.nn as nn
from typing import Tuple

class ConvVAE(nn.Module):
    """
    Convolutional Variational Autoencoder (VAE) for NASA HLS 4-band satellite data.
    
    Input: [B, 4, 64, 64]
    Encoder Output: Flattened to 8192 -> Latent mu, logvar [B, 256]
    Decoder: [B, 256] -> Linear 8192 -> Reshape [B, 128, 8, 8] -> Transposed Convs -> [B, 4, 64, 64]
    """
    def __init__(self, in_channels: int = 4, latent_dim: int = 256):
        super(ConvVAE, self).__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        
        # Encoder backbone matching Autoencoder
        self.encoder_conv = nn.Sequential(
            # Stage 1: [B, 4, 64, 64] -> [B, 32, 32, 32]
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Stage 2: [B, 32, 32, 32] -> [B, 64, 16, 16]
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Stage 3: [B, 64, 16, 16] -> [B, 128, 8, 8]
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.flatten_dim = 128 * 8 * 8  # 8192
        
        # Latent heads
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)
        
        # Decoder input project
        self.decoder_linear = nn.Sequential(
            nn.Linear(latent_dim, self.flatten_dim),
            nn.ReLU(inplace=True)
        )
        
        # Decoder upsampling matching Autoencoder structure
        self.decoder_conv = nn.Sequential(
            # Stage 1: [B, 128, 8, 8] -> [B, 64, 16, 16]
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Stage 2: [B, 64, 16, 16] -> [B, 32, 32, 32]
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Stage 3: [B, 32, 32, 32] -> [B, 16, 64, 64]
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            # Final output: [B, 16, 64, 64] -> [B, 4, 64, 64]
            nn.Conv2d(16, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes input into mu and logvar [B, latent_dim]."""
        conv_out = self.encoder_conv(x)
        flat = conv_out.view(conv_out.size(0), -1)
        mu = self.fc_mu(flat)
        logvar = self.fc_logvar(flat)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + std * epsilon
        epsilon ~ N(0, I)
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + std * eps
        else:
            return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decodes latent vector z [B, latent_dim] into patch [B, 4, 64, 64]."""
        linear_out = self.decoder_linear(z)
        reshaped = linear_out.view(linear_out.size(0), 128, 8, 8)
        return self.decoder_conv(reshaped)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass returning (reconstruction, mu, logvar).
        Returns:
            reconstruction: [B, 4, 64, 64]
            mu: [B, 256]
            logvar: [B, 256]
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar
