import torch
import torch.nn as nn
from typing import Tuple

class SpatialGenerator(nn.Module):
    """
    Spatial Layout Generator Network.
    Takes a 256-D latent vector z (from VAE / scenario) and synthesizes
    4-channel structural urban layout maps:
    Channel 0: Road Networks (Arterial, Collector, Local)
    Channel 1: Building Footprints & Density
    Channel 2: Parks, Green Corridors, & Urban Forest
    Channel 3: Blue Infrastructure / Water & Drainage Channels
    """
    def __init__(self, latent_dim: int = 256, out_channels: int = 4, ngf: int = 64):
        super(SpatialGenerator, self).__init__()
        self.latent_dim = latent_dim
        
        # Project latent to 4x4 feature volume: [B, ngf*8, 4, 4]
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, ngf * 8 * 4 * 4),
            nn.BatchNorm1d(ngf * 8 * 4 * 4),
            nn.ReLU(True)
        )
        
        # Progressive transposed convolutions: 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64
        self.deconv = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            
            # 8x8 -> 16x16
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            
            # 16x16 -> 32x32
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            # 32x32 -> 64x64
            nn.ConvTranspose2d(ngf, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b = z.size(0)
        h = self.fc(z).view(b, -1, 4, 4)
        return self.deconv(h)

class SpatialDiscriminator(nn.Module):
    """
    Spatial Patch Discriminator Network.
    Evaluates realistic connectivity of road layouts and morphological coherence of urban blocks.
    """
    def __init__(self, in_channels: int = 4, ndf: int = 64):
        super(SpatialDiscriminator, self).__init__()
        self.net = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 32x32 -> 16x16
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 16x16 -> 8x8
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
        # 8x8 -> 4x4
            nn.Conv2d(ndf * 4, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Global pooling & classification
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(ndf * 4, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(x.size(0))
