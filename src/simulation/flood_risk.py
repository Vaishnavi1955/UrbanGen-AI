import numpy as np
from typing import Dict, Any
from scipy.ndimage import gaussian_filter

def simulate_flood_risk(
    elevation_map: np.ndarray,
    impervious_surface: np.ndarray,
    blue_water: np.ndarray,
    sponge_infrastructure_pct: float = 0.25
) -> Dict[str, Any]:
    """
    Simulates Topographic Wetness Index (TWI), stormwater runoff accumulation,
    and localized flood vulnerability.
    """
    h, w = elevation_map.shape
    
    # Topographic Slope calculation
    gy, gx = np.gradient(elevation_map)
    slope = np.sqrt(gx**2 + gy**2)
    slope_rad = np.arctan(np.clip(slope, 0.001, 10.0))
    
    # Low-lying catchment depression factor
    depression = np.max(elevation_map) - elevation_map
    depression_norm = (depression - np.min(depression)) / (np.max(depression) - np.min(depression) + 1e-6)
    
    # Runoff coefficient (Higher for impervious concrete/roads, reduced by sponge parks)
    sponge_reduction = 1.0 - (0.6 * sponge_infrastructure_pct)
    runoff_factor = np.clip(impervious_surface * 0.8 * sponge_reduction, 0.1, 1.0)
    
    # Flood Risk Index Map (0.0 to 1.0)
    raw_flood = (depression_norm * 0.5 + runoff_factor * 0.35 + blue_water * 0.15) / (np.tan(slope_rad) + 0.1)
    flood_map = np.clip(raw_flood / (np.max(raw_flood) + 1e-6), 0.0, 1.0)
    
    high_risk_area_pct = float(np.mean(flood_map > 0.65) * 100)
    resilience_score = float(100.0 - (high_risk_area_pct * 1.2) + (sponge_infrastructure_pct * 20.0))
    resilience_score = np.clip(resilience_score, 10.0, 99.0)

    return {
        "flood_risk_map": flood_map,
        "high_risk_area_pct": high_risk_area_pct,
        "resilience_score": float(resilience_score),
        "sponge_capacity_mld": float(sponge_infrastructure_pct * 120.0)
    }
