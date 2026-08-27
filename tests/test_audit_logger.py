import pytest
from src.provenance.audit_logger import log_planning_event, get_recent_audit_logs

def test_audit_logging_and_retrieval():
    """Verify logging a planning event writes an immutable JSON record and returns a unique audit ID."""
    user_params = {"population": 1500000, "budget_cr": 5000, "green_target_pct": 30.0}
    dataset_versions = {"hls": "v002", "worldcover": "v200"}
    model_versions = {"autoencoder": "v1.0", "vae": "v1.0"}
    constraints = {"green_cover": "passed", "budget": "unconstrained"}
    weights = {"green": 0.25, "transit": 0.25}
    eval_results = {"best_plan": "Plan A", "score": 8.8}

    entry_id = log_planning_event(
        event_type="CANDIDATE_PLAN_GENERATION",
        user_parameters=user_params,
        dataset_versions=dataset_versions,
        model_versions=model_versions,
        random_seed=42,
        constraints=constraints,
        weights=weights,
        evaluation_results=eval_results
    )

    assert entry_id.startswith("URBAN-AUDIT-")
    logs = get_recent_audit_logs(limit=5)
    assert len(logs) > 0
    assert any(log.get("audit_id") == entry_id for log in logs)
