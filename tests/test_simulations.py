import pytest
import numpy as np
from src.simulation.aqi_predictor import predict_aqi_distribution
from src.simulation.traffic_simulator import simulate_traffic_congestion
from src.simulation.flood_risk import simulate_flood_risk
from src.simulation.uhi_carbon import simulate_uhi_and_carbon
from src.simulation.resource_demand import simulate_resource_demands

def test_environmental_simulations():
    """Verify all physical and environmental simulator outputs."""
    h, w = 64, 64
    roads = np.random.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    buildings = np.random.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    green = np.random.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    water = np.random.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    elevation = np.random.uniform(10.0, 500.0, (h, w)).astype(np.float32)

    # 1. AQI
    aqi_res = predict_aqi_distribution(roads, green, elevation)
    assert aqi_res["aqi_map"].shape == (h, w)
    assert "mean_aqi" in aqi_res
    assert aqi_res["mean_aqi"] > 0

    # 2. Traffic
    trf_res = simulate_traffic_congestion(roads, buildings)
    assert trf_res["vc_ratio_map"].shape == (h, w)
    assert "average_speed_kmh" in trf_res

    # 3. Flood
    fld_res = simulate_flood_risk(elevation, buildings, water)
    assert fld_res["flood_risk_map"].shape == (h, w)
    assert "resilience_score" in fld_res

    # 4. UHI & Carbon
    uhi_res = simulate_uhi_and_carbon(buildings, roads, green, water)
    assert uhi_res["uhi_anomaly_map"].shape == (h, w)
    assert "net_carbon_tco2" in uhi_res

    # 5. Resources
    res_res = simulate_resource_demands(population=1000000)
    assert "water" in res_res
    assert "electricity" in res_res
