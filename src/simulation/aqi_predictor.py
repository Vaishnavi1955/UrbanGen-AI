import numpy as np
from typing import Dict, Any, Tuple
from scipy.ndimage import gaussian_filter

def predict_aqi_distribution(
    roads_density: np.ndarray,
    green_cover: np.ndarray,
    elevation_map: np.ndarray,
    baseline_aqi: float = 140.0,
    ev_transit_ratio: float = 0.5
) -> Dict[str, Any]:
    """
    Predicts spatial Air Quality Index (AQI), PM2.5, PM10, and NO2 dispersion.
    - Road emissions produce localized emission plumes.
    - EV Transit ratio scales down vehicular emission intensity.
    - Green corridors / forests act as particulate filters (deposition).
    - Elevation slope facilitates wind dispersion in ventilated valleys.
    """
    h, w = roads_density.shape
    
    # Vehicular emission factor
    emission_factor = (1.0 - 0.6 * ev_transit_ratio)
    raw_emissions = roads_density * emission_factor * 1.5
    
    # Gaussian dispersion across surrounding neighborhoods (sigma=2.5)
    dispersion = gaussian_filter(raw_emissions, sigma=2.5)
    
    # Vegetation particulate absorption factor (up to 40% reduction)
    green_filter = gaussian_filter(green_cover, sigma=1.5) * 0.45
    
    # Topographic ventilation factor
    topo_grad_y, topo_grad_x = np.gradient(elevation_map)
    ventilation = np.sqrt(topo_grad_x**2 + topo_grad_y**2) * 0.15

    # Net AQI Field
    aqi_delta = (dispersion - green_filter - ventilation) * 80.0
    aqi_map = np.clip(baseline_aqi + aqi_delta, 25.0, 450.0)

    # Calculate standard pollutant sub-indices
    pm25_map = aqi_map * 0.58
    pm10_map = aqi_map * 0.92
    no2_map = aqi_map * 0.45 * emission_factor

    mean_aqi = float(np.mean(aqi_map))
    category = "Good (0-50)" if mean_aqi <= 50 else \
               "Satisfactory (51-100)" if mean_aqi <= 100 else \
               "Moderate (101-200)" if mean_aqi <= 200 else \
               "Poor (201-300)" if mean_aqi <= 300 else "Very Poor / Severe (300+)"

    return {
        "aqi_map": aqi_map,
        "pm25_map": pm25_map,
        "pm10_map": pm10_map,
        "no2_map": no2_map,
        "mean_aqi": mean_aqi,
        "min_aqi": float(np.min(aqi_map)),
        "max_aqi": float(np.max(aqi_map)),
        "category": category
    }
