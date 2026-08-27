import numpy as np
from typing import Dict, Any

def simulate_resource_demands(
    population: int = 1500000,
    commercial_share: float = 0.25,
    industrial_share: float = 0.15,
    smart_grid_efficiency: float = 0.18
) -> Dict[str, Any]:
    """
    Simulates municipal resource consumption:
    - Water demand in MLD (Million Litres per Day) at 135 LPCD standard.
    - Electrical power demand in MWh/day and peak MW load.
    """
    # Water Consumption (135 Litres per capita per day + commercial/industrial allowance)
    domestic_water_mld = (population * 135) / 1e6
    non_domestic_water_mld = domestic_water_mld * (0.2 + commercial_share * 0.4 + industrial_share * 0.6)
    total_water_mld = domestic_water_mld + non_domestic_water_mld
    recycled_water_mld = total_water_mld * 0.35  # Dual plumbing recycling

    # Electricity Consumption (4.5 kWh/capita/day base)
    base_mwh_day = (population * 4.5) / 1000.0
    commercial_industrial_mwh = base_mwh_day * (0.4 + commercial_share * 0.8 + industrial_share * 1.2)
    raw_power_mwh = base_mwh_day + commercial_industrial_mwh
    
    # Net demand with smart grid savings
    net_power_mwh = raw_power_mwh * (1.0 - smart_grid_efficiency)
    solar_rooftop_generation_mwh = net_power_mwh * 0.22  # 22% renewable rooftop target
    peak_grid_load_mw = (net_power_mwh / 24.0) * 1.6

    return {
        "water": {
            "total_demand_mld": float(total_water_mld),
            "domestic_mld": float(domestic_water_mld),
            "recycled_mld": float(recycled_water_mld),
            "net_freshwater_mld": float(total_water_mld - recycled_water_mld)
        },
        "electricity": {
            "total_demand_mwh_day": float(net_power_mwh),
            "peak_load_mw": float(peak_grid_load_mw),
            "solar_generation_mwh_day": float(solar_rooftop_generation_mwh),
            "grid_import_mwh_day": float(net_power_mwh - solar_rooftop_generation_mwh)
        }
    }
