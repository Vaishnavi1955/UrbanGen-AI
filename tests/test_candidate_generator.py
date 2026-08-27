import pytest
import numpy as np
from src.planning.candidate_generator import generate_candidate_plans

def test_generate_candidate_plans():
    """Verify Candidate Plan generation records provenance, ID, and constraint evaluations."""
    mock_candidates = [
        {
            "candidate_id": 1,
            "patch_data": np.random.uniform(0, 1, (4, 64, 64)).astype(np.float32),
            "rgb_composite": np.random.uniform(0, 1, (64, 64, 3)).astype(np.float32),
            "latent_vector": np.random.randn(256).astype(np.float32),
            "metrics": {"green_cover_pct": 28.0}
        }
    ]
    user_inputs = {
        "user_budget_cr": 4500.0,
        "target_green_pct": 25.0,
        "target_transit_pct": 50.0
    }

    plans = generate_candidate_plans(mock_candidates, user_inputs, random_seed=42)
    assert len(plans) == 3
    assert "Plan A (Max Sustainability)" in plans
    for name, p_data in plans.items():
        assert p_data["plan_id"].startswith("PLAN-")
        assert "provenance" in p_data
        assert p_data["provenance"]["random_seed"] == 42
        assert "constraints_evaluation" in p_data
