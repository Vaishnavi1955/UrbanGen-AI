import pytest
from src.evaluation.engine import score_single_plan, run_mcda_evaluation

def test_mcda_evaluation_transparent_scoring():
    """Verify MCDA transparent scoring and score breakdowns without fabricated metrics."""
    plans = {
        "Plan A (Max Sustainability)": {
            "plan_id": "PLAN-A1",
            "metrics": {
                "green_cover_pct": 35.0,
                "transit_score": 80.0,
                "mean_slope_deg": 4.5,
                "walkability_score": 85.0,
                "flood_resilience": 88.0
            }
        },
        "Plan B (Balanced Transit Growth)": {
            "plan_id": "PLAN-B1",
            "metrics": {
                "green_cover_pct": 28.0,
                "transit_score": 85.0,
                "mean_slope_deg": 5.0,
                "walkability_score": 80.0,
                "flood_resilience": 78.0
            }
        }
    }

    eval_result = run_mcda_evaluation(plans, target_green_pct=30.0)
    assert len(eval_result["ranking"]) == 2
    assert "best_plan" in eval_result
    best = eval_result["best_plan_details"]
    assert "criteria_scores" in best
    assert "green_coverage" in best["criteria_scores"]
    assert "accessibility" in best["criteria_scores"]
    assert "cost_status" in best
    assert "Cost model not calibrated" in best["cost_status"]
