import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, List, Tuple

ZONING_CLASSES = {
    0: {"name": "Low-Impact Residential (R1/R2)", "color": "#FFEB3B", "code": "RES-L"},
    1: {"name": "High-Density Mixed-Use (TOD)", "color": "#FF9800", "code": "MIX-TOD"},
    2: {"name": "Commercial & Innovation Tech Hub", "color": "#F44336", "code": "COM-TECH"},
    3: {"name": "Eco-Industrial & Logistics", "color": "#9C27B0", "code": "IND-ECO"},
    4: {"name": "Public Parks & Wetland Reserves", "color": "#4CAF50", "code": "PARK-ECO"},
    5: {"name": "Civic, Healthcare & Education", "color": "#2196F3", "code": "CIVIC-PUB"}
}

class UrbanPlanningTransformer(nn.Module):
    """
    Spatial Attention Urban Planning Transformer.
    Takes latent spatial embeddings [B, 64, d_model] and generates:
    1. Parcel Zoning Classification Map (6 classes)
    2. Capital Infrastructure Budget Allocation Vector
    3. Policy & Resiliency Constraint Embeddings
    """
    def __init__(
        self,
        in_channels: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        num_zoning_classes: int = 6
    ):
        super(UrbanPlanningTransformer, self).__init__()
        self.d_model = d_model
        
        # Spatial Patch Embedding: [B, 4, 64, 64] -> grid of 8x8 patches (64 tokens)
        self.patch_proj = nn.Conv2d(in_channels, d_model, kernel_size=8, stride=8)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Zoning classification head (projects back to 64x64 zoning map)
        self.zoning_head = nn.Sequential(
            nn.ConvTranspose2d(d_model, 64, kernel_size=4, stride=4),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, num_zoning_classes, kernel_size=2, stride=2)
        )
        
        # Budget & Infrastructure Head
        self.budget_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(True),
            nn.Linear(64, 5),  # [Transit, Green Infra, Renewable Energy, Water/Drainage, Civic]
            nn.Softmax(dim=-1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.size(0)
        # Patch projection: [B, d_model, 8, 8]
        feat = self.patch_proj(x)
        tokens = feat.flatten(2).transpose(1, 2) + self.pos_embed
        
        encoded = self.transformer_encoder(tokens)  # [B, 64, d_model]
        
        # Reshape for zoning deconv
        encoded_2d = encoded.transpose(1, 2).view(b, self.d_model, 8, 8)
        zoning_logits = self.zoning_head(encoded_2d)  # [B, 6, 64, 64]
        
        # Global pooling for budget allocation
        pooled = encoded.mean(dim=1)
        budget_alloc = self.budget_head(pooled)  # [B, 5]
        
        return zoning_logits, budget_alloc
