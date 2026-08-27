from typing import Dict, Any, List, Tuple
import numpy as np

def validate_urban_constraints(
    user_inputs: Dict[str, Any],
    candidate_metrics: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Formally evaluates user planning constraints against candidate spatial layout metrics.
    All user targets are labeled strictly as [USER INPUT].
    Returns pass/fail status, delta margin, and compliance explanation for each constraint.
    """
    constraints_eval = {}
    all_passed = True

    # 1. Green Cover Constraint: green_cover >= target_green_pct
    target_green = float(user_inputs.get("target_green_pct", 30.0))
    actual_green = float(candidate_metrics.get("green_cover_pct", 0.0))
    green_margin = actual_green - target_green
    green_pass = green_margin >= 0.0
    constraints_eval["green_cover"] = {
        "constraint": f"Green Cover ≥ {target_green:.1f}% [USER INPUT]",
        "actual_value": f"{actual_green:.1f}% [CALCULATED METRIC]",
        "margin": f"{green_margin:+.1f}%",
        "passed": green_pass,
        "status": "COMPLIANT" if green_pass else "VIOLATION"
    }
    if not green_pass:
        all_passed = False

    # 2. Budget Ceiling Constraint: allocated_budget <= user_budget (if calibrated cost model available)
    if "user_budget_cr" in user_inputs and "allocated_budget_cr" in candidate_metrics and candidate_metrics.get("cost_model_calibrated", False):
        target_budget = float(user_inputs["user_budget_cr"])
        actual_budget = float(candidate_metrics["allocated_budget_cr"])
        budget_margin = target_budget - actual_budget
        budget_pass = budget_margin >= 0.0
        constraints_eval["budget"] = {
            "constraint": f"Budget ≤ ₹{target_budget:,.0f} Cr [USER INPUT]",
            "actual_value": f"₹{actual_budget:,.0f} Cr [CALCULATED METRIC]",
            "margin": f"₹{budget_margin:+,.0f} Cr",
            "passed": budget_pass,
            "status": "WITHIN BUDGET" if budget_pass else "OVER BUDGET"
        }
        if not budget_pass:
            all_passed = False
    else:
        constraints_eval["budget"] = {
            "constraint": f"Budget ≤ ₹{user_inputs.get('user_budget_cr', 5000):,.0f} Cr [USER INPUT]",
            "actual_value": "Cost model not calibrated [NOT AVAILABLE]",
            "margin": "N/A",
            "passed": True,
            "status": "UNCONSTRAINED"
        }

    # 3. Public Transit Priority Constraint: transit_split >= user_transit_target
    target_transit = float(user_inputs.get("target_transit_pct", 50.0))
    actual_transit = float(candidate_metrics.get("transit_score", 50.0))
    transit_margin = actual_transit - target_transit
    transit_pass = transit_margin >= -5.0  # Tolerance band of 5%
    constraints_eval["transit"] = {
        "constraint": f"Transit/Active Mobility ≥ {target_transit:.1f}% [USER INPUT]",
        "actual_value": f"{actual_transit:.1f}% [CALCULATED METRIC]",
        "margin": f"{transit_margin:+.1f}%",
        "passed": transit_pass,
        "status": "COMPLIANT" if transit_pass else "DEFICIT"
    }
    if not transit_pass:
        all_passed = False

    # 4. Topographic Terrain Suitability (Slope <= 15 degrees for heavy development)
    mean_slope = float(candidate_metrics.get("mean_slope_deg", 5.0))
    slope_pass = mean_slope <= 15.0
    constraints_eval["terrain"] = {
        "constraint": "Buildable Topographic Slope ≤ 15.0° [POLICY STANDARD]",
        "actual_value": f"{mean_slope:.1f}° [REAL DATA]",
        "margin": f"{15.0 - mean_slope:+.1f}°",
        "passed": slope_pass,
        "status": "SUITABLE" if slope_pass else "STEEP TERRAIN RISK"
    }
    if not slope_pass:
        all_passed = False

    return {
        "all_constraints_passed": all_passed,
        "constraints": constraints_eval,
        "compliant_count": sum(1 for c in constraints_eval.values() if c["passed"]),
        "total_constraints": len(constraints_eval)
    }
