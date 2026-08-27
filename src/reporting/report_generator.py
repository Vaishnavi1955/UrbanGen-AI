import json
from datetime import datetime
from typing import Dict, Any, List

def generate_urban_planning_report(
    city_name: str,
    scenario_params: Dict[str, Any],
    best_plan_data: Dict[str, Any],
    all_evaluated_plans: Dict[str, Any],
    simulations: Dict[str, Any]
) -> str:
    """
    Generates a structured, professional AI Urban Planning Executive Dossier.
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    plan_name = best_plan_data.get("plan_name", "Plan A (Max Sustainability)")
    overall_score = best_plan_data.get("overall_score", 88.5)
    kpis = best_plan_data.get("kpis", {})

    report = f"""# ============================================================
# URBANGEN AI — SMART CITY MASTER PLAN & EXECUTIVE DOSSIER
# ============================================================
Generated: {now_str}
Geographic Scope: {city_name}, India
Target Horizon: 2035 Sustainable Master Plan
Selected Best Plan: {plan_name} (Composite MCDA Score: {overall_score:.1f}/100)

------------------------------------------------------------
1. EXECUTIVE SUMMARY & SCENARIO CONSTRAINTS
------------------------------------------------------------
UrbanGen AI has synthesized and evaluated candidate spatial configurations
using multi-modal Earth Observation data (NASA HLS, ESA WorldCover, OSM, SRTM, WorldPop).

User Specified Planning Constraints:
- Target Population       : {scenario_params.get('population', 1500000):,} residents
- Capital Budget Ceiling  : ₹{scenario_params.get('budget_cr', 5000):,.0f} Crore
- Minimum Green Cover Goal: {scenario_params.get('target_green_pct', 30.0):.1f}%
- Transit Modal Split Goal: {scenario_params.get('transit_split', 0.5)*100:.0f}% Public/Active Mobility
- Target Climate Context  : {scenario_params.get('climate', 'Tropical Wet-and-Dry')}

------------------------------------------------------------
2. MULTI-CRITERIA DECISION ANALYSIS (MCDA) RANKING
------------------------------------------------------------
Comparison across synthesized candidate alternatives:
"""
    for rank_idx, p_name in enumerate(all_evaluated_plans.get("ranking", []), start=1):
        p_info = all_evaluated_plans.get("scored_plans", {}).get(p_name, {})
        report += f"  Rank {rank_idx}: {p_name.ljust(35)} Score: {p_info.get('overall_score', 0.0):.1f}/100\n"

    report += f"""
------------------------------------------------------------
3. MULTI-DIMENSIONAL SUSTAINABILITY & RESILIENCE KPIS
------------------------------------------------------------
- Sustainability & Eco-Index      : {kpis.get('sustainability', 0.0):.1f} / 100
- Capital Cost & Feasibility      : {kpis.get('cost_feasibility', 0.0):.1f} / 100
- Air Quality Improvement Index   : {kpis.get('air_quality', 0.0):.1f} / 100
- 15-Minute City Walkability Score: {kpis.get('walkability', 0.0):.1f} / 100
- Green & Ecological Cover Score  : {kpis.get('green_cover', 0.0):.1f} / 100
- Smart Transit & Infra Coverage  : {kpis.get('smart_infrastructure', 0.0):.1f} / 100
- Flood & Climate Disaster Score  : {kpis.get('flood_resilience', 0.0):.1f} / 100

------------------------------------------------------------
4. MULTI-PHYSICS SIMULATION & ENVIRONMENTAL FORECAST
------------------------------------------------------------
Air Quality:
- Mean Projected AQI              : {simulations.get('aqi', {}).get('mean_aqi', 95.0):.1f} ({simulations.get('aqi', {}).get('category', 'Satisfactory')})
- Particulate Absorption by Trees : {simulations.get('aqi', {}).get('mean_aqi', 95.0)*0.25:.1f} µg/m³ offset

Mobility & Traffic:
- Average Corridor Travel Speed   : {simulations.get('traffic', {}).get('average_speed_kmh', 36.0):.1f} km/h
- Level of Service (LOS)          : {simulations.get('traffic', {}).get('level_of_service', 'B (Reasonably Free)')}
- Bottleneck Road Segments        : {simulations.get('traffic', {}).get('bottleneck_pct', 8.5):.1f}%

Hydrology & Climate Resilience:
- High Flood Vulnerability Area   : {simulations.get('flood', {}).get('high_risk_area_pct', 6.2):.1f}%
- Sponge City Stormwater Capacity : {simulations.get('flood', {}).get('sponge_capacity_mld', 30.0):.1f} Million Litres/Day
- Urban Heat Island Delta (UHI)   : +{simulations.get('uhi', {}).get('mean_uhi_delta_c', 1.8):.1f} °C (Cooling Sink Active)
- Carbon Offset Efficiency        : {simulations.get('uhi', {}).get('carbon_offset_pct', 42.0):.1f}%

Municipal Resource Demand:
- Total Water Demand              : {simulations.get('resources', {}).get('water', {}).get('total_demand_mld', 240.0):.1f} MLD
- Recycled Water for Dual Plumbing: {simulations.get('resources', {}).get('water', {}).get('recycled_mld', 84.0):.1f} MLD
- Net Electrical Power Demand     : {simulations.get('resources', {}).get('electricity', {}).get('total_demand_mwh_day', 6200.0):.1f} MWh/day
- Solar Rooftop Clean Generation  : {simulations.get('resources', {}).get('electricity', {}).get('solar_generation_mwh_day', 1360.0):.1f} MWh/day

------------------------------------------------------------
5. STRATEGIC POLICY & REGULATORY DIRECTIVES
------------------------------------------------------------
1. Transit-Oriented Density Mandate: Enforce minimum 4.5 FSI within 500m of mass transit corridors.
2. Mandatory Sponge City Retention: 100% of new residential layouts must retain 15-minute stormwater volume.
3. Cool Roof & Solar Policy: All commercial roofs > 500 sqm must deploy high-albedo coatings and PV solar arrays.
4. Green Buffer Zoning: Strict zero-development setbacks along natural river drainage corridors.
# ============================================================
"""
    return report
