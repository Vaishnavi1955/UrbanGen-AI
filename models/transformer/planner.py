import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

from models.transformer.model import UrbanPlanningTransformer, ZONING_CLASSES
from src.utils.config import get_project_root, load_model_config

BUDGET_SECTORS = [
    "Rapid Transit & Active Mobility",
    "Urban Forests & Sponge Infrastructure",
    "Decentralized Renewable Grid",
    "Stormwater, Flood Barriers & Water Treatment",
    "Civic Healthcare & Smart Logistics"
]

def load_urban_transformer(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None
) -> UrbanPlanningTransformer:
    """Loads the Urban Planning Transformer model."""
    root = get_project_root()
    cfg = load_model_config()["transformer"]

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = UrbanPlanningTransformer(
        in_channels=4,
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_encoder_layers"],
        num_zoning_classes=cfg["num_zoning_classes"]
    ).to(device)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt)

    model.eval()
    return model

def run_transformer_planning(
    model: UrbanPlanningTransformer,
    spatial_tensor: Union[np.ndarray, torch.Tensor],
    total_budget_cr: float = 5000.0,
    device: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executes transformer zoning generation, budget allocation, and policy explanation.
    """
    if device is None:
        device = next(model.parameters()).device

    if isinstance(spatial_tensor, np.ndarray):
        x_tensor = torch.from_numpy(spatial_tensor).float().to(device)
    else:
        x_tensor = spatial_tensor.float().to(device)

    if x_tensor.ndim == 3:
        x_tensor = x_tensor.unsqueeze(0)

    model.eval()
    with torch.no_grad():
        zoning_logits, budget_alloc_tensor = model(x_tensor)

    zoning_map = torch.argmax(zoning_logits, dim=1).squeeze(0).cpu().numpy()  # (64, 64)
    budget_pcts = budget_alloc_tensor.squeeze(0).cpu().numpy()

    # Calculate zoning land share percentages
    total_cells = 64 * 64
    zoning_shares = {}
    for z_id, info in ZONING_CLASSES.items():
        count = int(np.sum(zoning_map == z_id))
        pct = float((count / total_cells) * 100)
        zoning_shares[info["name"]] = {
            "code": info["code"],
            "color": info["color"],
            "area_pct": pct,
            "cells": count
        }

    # Calculate sector budget allocation
    budget_distribution = {}
    for idx, sector in enumerate(BUDGET_SECTORS):
        allocated_cr = float(budget_pcts[idx] * total_budget_cr)
        budget_distribution[sector] = {
            "percentage": float(budget_pcts[idx] * 100),
            "allocated_cr": allocated_cr
        }

    # Policy and explanation narrative
    narrative = (
        f"Master Plan integrates {zoning_shares['High-Density Mixed-Use (TOD)']['area_pct']:.1f}% Transit-Oriented Development "
        f"with {zoning_shares['Public Parks & Wetland Reserves']['area_pct']:.1f}% ecological green cover. "
        f"Capital budget of ₹{total_budget_cr:,.0f} Cr allocates {budget_distribution['Rapid Transit & Active Mobility']['percentage']:.1f}% "
        f"to zero-emission mobility corridors and {budget_distribution['Urban Forests & Sponge Infrastructure']['percentage']:.1f}% "
        f"to climate-adaptive sponge city interventions."
    )

    return {
        "zoning_map": zoning_map,
        "zoning_shares": zoning_shares,
        "budget_distribution": budget_distribution,
        "total_budget_cr": total_budget_cr,
        "narrative": narrative
    }
