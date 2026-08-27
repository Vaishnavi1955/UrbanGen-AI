import pytest
import torch
import numpy as np
from models.transformer.model import UrbanPlanningTransformer, ZONING_CLASSES
from models.transformer.planner import run_transformer_planning

def test_transformer_shapes():
    """Verify Transformer zoning and budget heads."""
    model = UrbanPlanningTransformer(in_channels=4, d_model=64, nhead=2, num_layers=2)
    x = torch.rand(2, 4, 64, 64)
    
    zoning_logits, budget_alloc = model(x)
    assert zoning_logits.shape == (2, 6, 64, 64)
    assert budget_alloc.shape == (2, 5)
    assert torch.allclose(budget_alloc.sum(dim=-1), torch.ones(2), atol=1e-3)

def test_run_transformer_planning():
    """Verify planning narrative, zoning shares, and budget allocation."""
    model = UrbanPlanningTransformer(in_channels=4, d_model=64, nhead=2, num_layers=2)
    sample_tensor = np.random.uniform(0.0, 1.0, (4, 64, 64)).astype(np.float32)
    
    res = run_transformer_planning(model, sample_tensor, total_budget_cr=6000.0)
    assert res["zoning_map"].shape == (64, 64)
    assert len(res["zoning_shares"]) == len(ZONING_CLASSES)
    assert "narrative" in res
    assert res["total_budget_cr"] == 6000.0
