import pytest
from src.constraints.engine import validate_urban_constraints

def test_constraints_validation_pass():
    """Verify constraint validation when all user criteria are satisfied."""
    user_inputs = {
        "target_green_pct": 25.0,
        "target_transit_pct": 50.0,
        "user_budget_cr": 5000.0
    }
    candidate_metrics = {
        "green_cover_pct": 32.0,
        "transit_score": 60.0,
        "mean_slope_deg": 5.2,
        "cost_model_calibrated": False
    }

    res = validate_urban_constraints(user_inputs, candidate_metrics)
    assert res["all_constraints_passed"] is True
    assert res["compliant_count"] == res["total_constraints"]
    assert "green_cover" in res["constraints"]
    assert res["constraints"]["green_cover"]["passed"] is True

def test_constraints_validation_violation():
    """Verify constraint validation detects green cover violations."""
    user_inputs = {
        "target_green_pct": 45.0,
        "target_transit_pct": 50.0
    }
    candidate_metrics = {
        "green_cover_pct": 20.0,
        "transit_score": 55.0,
        "mean_slope_deg": 4.0
    }

    res = validate_urban_constraints(user_inputs, candidate_metrics)
    assert res["all_constraints_passed"] is False
    assert res["constraints"]["green_cover"]["passed"] is False
