import numpy as np
from typing import Dict, Any
from scipy.ndimage import gaussian_filter

def simulate_uhi_and_carbon(
    buildings_map: np.ndarray,
    roads_map: np.ndarray,
    green_map: np.ndarray,
    water_map: np.ndarray,
    city_population: int = 1500000,
    ev_transit_ratio: float = 0.5
) -> Dict[str, Any]:
    """
    Simulates Urban Heat Island (UHI) surface temperature anomalies (deg C)
    and annual carbon emission / sequestration budget (tCO2e/year).
    """
    # Thermal mass accumulation: Concrete buildings & asphalt roads
    thermal_mass = gaussian_filter(buildings_map * 0.6 + roads_map * 0.4, sigma=2.0)
    
    # Cooling sinks: Evapotranspiration from trees & thermal inertia of water
    cooling_sinks = gaussian_filter(green_map * 0.7 + water_map * 0.3, sigma=2.0)
    
    # UHI temperature anomaly (relative to rural baseline in deg C)
    uhi_anomaly_map = np.clip((thermal_mass - cooling_sinks) * 6.5 + 1.2, -1.5, 7.5)
    mean_uhi_delta = float(np.mean(uhi_anomaly_map))
    
    # Carbon Estimation (tCO2e / year)
    # Baseline emissions per capita: ~1.8 tCO2e/capita in Indian urban context
    baseline_emissions = city_population * 1.8
    transport_savings = baseline_emissions * 0.28 * ev_transit_ratio
    green_sequestration = float(np.sum(green_map) * 120.0)  # trees sequester CO2
    
    net_carbon_tco2 = max(0.0, baseline_emissions - transport_savings - green_sequestration)
    carbon_offset_pct = float(min(100.0, ((transport_savings + green_sequestration) / (baseline_emissions + 1e-6)) * 100))

    return {
        "uhi_anomaly_map": uhi_anomaly_map,
        "mean_uhi_delta_c": mean_uhi_delta,
        "max_uhi_delta_c": float(np.max(uhi_anomaly_map)),
        "baseline_carbon_tco2": baseline_emissions,
        "net_carbon_tco2": net_carbon_tco2,
        "carbon_offset_pct": carbon_offset_pct
    }
