import numpy as np
from typing import Dict, Any
from scipy.ndimage import gaussian_filter

def simulate_traffic_congestion(
    roads_map: np.ndarray,
    buildings_density: np.ndarray,
    transit_modal_split: float = 0.45,
    city_population: int = 1500000
) -> Dict[str, Any]:
    """
    Macroscopic traffic simulation estimating trip attraction, volume-to-capacity (V/C),
    average travel speeds, and bottleneck congestion heatmaps.
    """
    h, w = roads_map.shape
    
    # Trip generation from residential/commercial buildings
    trip_generation = gaussian_filter(buildings_density, sigma=2.0) * (city_population / 1e6)
    
    # Private vehicle demand after public transit absorption
    private_veh_demand = trip_generation * (1.0 - 0.7 * transit_modal_split)
    
    # Road Network Capacity (based on arterial connectivity)
    road_capacity = np.clip(roads_map * 1.8 + 0.1, 0.1, 2.0)
    
    # Volume-to-Capacity (V/C) Ratio
    vc_ratio = np.clip(private_veh_demand / road_capacity, 0.0, 2.5) * roads_map
    
    # Average Corridor Speed (Free flow: 50 km/h, congested: down to 10 km/h)
    speed_map = np.where(roads_map > 0.05, 50.0 / (1.0 + 0.15 * (vc_ratio ** 4)), 0.0)
    
    avg_speed = float(np.mean(speed_map[roads_map > 0.05])) if np.any(roads_map > 0.05) else 45.0
    bottleneck_pct = float(np.sum(vc_ratio > 1.2) / (np.sum(roads_map > 0.05) + 1e-6) * 100)
    
    level_of_service = "A (Free Flow)" if avg_speed >= 40 else \
                       "B (Reasonably Free)" if avg_speed >= 32 else \
                       "C (Stable Flow)" if avg_speed >= 24 else \
                       "D (Approaching Unstable)" if avg_speed >= 18 else "E/F (Severe Congestion)"

    return {
        "vc_ratio_map": vc_ratio,
        "speed_map": speed_map,
        "average_speed_kmh": avg_speed,
        "bottleneck_pct": bottleneck_pct,
        "level_of_service": level_of_service
    }
