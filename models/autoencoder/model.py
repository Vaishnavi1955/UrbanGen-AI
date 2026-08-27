import torch
import torch.nn as nn
from typing import Tuple

class ConvAutoencoder(nn.Module):
    """
    Convolutional Denoising Autoencoder for NASA HLS 4-band satellite data.
    
    Input: [B, 4, 64, 64]
    Encoder Output (Latent): [B, 128, 8, 8]
    Decoder Output: [B, 4, 64, 64]
    """
    def __init__(self, in_channels: int = 4):
        super(ConvAutoencoder, self).__init__()
        
        # Encoder: 64x64 -> 32x32 -> 16x16 -> 8x8
        self.encoder = nn.Sequential(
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
        
        # Decoder: 8x8 -> 16x16 -> 32x32 -> 64x64
        self.decoder = nn.Sequential(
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
            
            # Final reconstruction: [B, 16, 64, 64] -> [B, 4, 64, 64]
            nn.Conv2d(16, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Passes input through encoder to obtain latent representation [B, 128, 8, 8]."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decodes latent representation [B, 128, 8, 8] into reconstructed patch [B, 4, 64, 64]."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning (reconstruction, latent).
        Returns:
            reconstruction: [B, 4, 64, 64]
            latent: [B, 128, 8, 8]
        """
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction, latent
