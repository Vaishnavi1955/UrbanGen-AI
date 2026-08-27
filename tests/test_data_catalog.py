import pytest
from src.provenance.data_catalog import load_data_catalog, get_live_dataset_status, get_live_model_status

def test_data_catalog_structure():
    """Verify data_catalog.json contains all 5 primary datasets with complete metadata."""
    catalog = load_data_catalog()
    assert "datasets" in catalog
    ds = catalog["datasets"]
    assert "hls_s30" in ds
    assert "worldcover" in ds
    assert "openstreetmap" in ds
    assert "copernicus_dem" in ds
    assert "worldpop" in ds

    # Verify provenance fields
    for name, item in ds.items():
        assert "source" in item
        assert "spatial_resolution" in item
        assert "crs" in item
        assert "license" in item

def test_live_status_reporting():
    """Verify live status scanning returns valid CONNECTED or NOT CONFIGURED flags."""
    status = get_live_dataset_status()
    assert len(status) == 5
    for key in ["hls_s30", "worldcover", "openstreetmap", "copernicus_dem", "worldpop"]:
        assert key in status
        assert status[key]["status"] in ["CONNECTED", "NOT CONFIGURED"]
        assert isinstance(status[key]["file_count"], int)

def test_live_model_status():
    """Verify live model status reports valid trained states."""
    models = get_live_model_status()
    assert "Autoencoder" in models
    assert "VAE" in models
    assert "Diffusion" in models
