import pytest
from src.governance.model_cards import get_model_card, MODEL_CARDS
from src.governance.ethical_framework import get_responsible_ai_framework

def test_model_cards_completeness():
    """Verify all neural models have complete structured model cards."""
    for key in ["autoencoder", "vae", "latent_diffusion"]:
        card = get_model_card(key)
        assert "model_name" in card
        assert "purpose" in card
        assert "input_specification" in card
        assert "output_specification" in card
        assert "limitations" in card
        assert len(card["limitations"]) > 0
        assert "intended_use" in card
        assert "prohibited_use" in card

def test_responsible_ai_pillars():
    """Verify the 12 ethical pillars are present and clearly articulated."""
    pillars = get_responsible_ai_framework()
    assert len(pillars) == 12
    pillar_titles = [p["pillar"] for p in pillars]
    assert any("Human-in-the-Loop" in t for t in pillar_titles)
    assert any("Provenance" in t for t in pillar_titles)
    assert any("Non-Autonomous" in t for t in pillar_titles)
