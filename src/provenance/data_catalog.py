import os
import json
import glob
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from src.utils.config import get_project_root

def load_data_catalog() -> Dict[str, Any]:
    """Loads the static data catalog configuration."""
    root = get_project_root()
    catalog_path = root / "data_catalog.json"
    if not catalog_path.exists():
        raise FileNotFoundError(f"data_catalog.json not found at {catalog_path}")
    with open(catalog_path, "r", encoding="utf-8") as f:
        return json.load(f)

def get_live_dataset_status() -> Dict[str, Dict[str, Any]]:
    """
    Scans the actual filesystem to determine real-world availability,
    file counts, last modified timestamps, and provenance for each dataset.
    """
    root = get_project_root()
    catalog = load_data_catalog()
    datasets = catalog.get("datasets", {})
    
    status_report = {}
    pune_dir = root / "pune_datasets"
    patches_dir = root / "data" / "patches"

    # 1. HLS S30
    hls_files = (
        list(pune_dir.glob("hls_s30_*.tif"))
        + list((root / "UrbanGen_AI_Pune" / "hls_scenes").glob("*.tif"))
        + list((root / "UrbanGen_AI_Pune" / "hls_scenes").glob("*.npz"))
        + list((root / "data" / "raw" / "hls").glob("*.tif"))
        + list(patches_dir.glob("**/*.npz"))
    )
    
    hls_connected = len(hls_files) > 0
    status_report["hls_s30"] = {
        "name": datasets.get("hls_s30", {}).get("name", "NASA HLS S30"),
        "status": "CONNECTED" if hls_connected else "NOT CONFIGURED",
        "file_count": len(hls_files),
        "files": [f.name for f in hls_files[:5]],
        "last_processed": datetime.fromtimestamp(hls_files[0].stat().st_mtime).strftime("%Y-%m-%d %H:%M") if hls_files else "N/A",
        "source": datasets.get("hls_s30", {}).get("source", "NASA / MPC"),
        "resolution": datasets.get("hls_s30", {}).get("spatial_resolution", "30m"),
        "license": datasets.get("hls_s30", {}).get("license", "Open Data")
    }

    # 2. ESA WorldCover
    wc_files = list(pune_dir.glob("worldcover_*.tif")) + list(pune_dir.glob("worldcover_*.npz"))
    wc_connected = len(wc_files) > 0
    status_report["worldcover"] = {
        "name": datasets.get("worldcover", {}).get("name", "ESA WorldCover 10m v200 (2021)"),
        "status": "CONNECTED" if wc_connected else "NOT CONFIGURED",
        "file_count": len(wc_files),
        "files": [f.name for f in wc_files[:5]],
        "last_processed": datetime.fromtimestamp(wc_files[0].stat().st_mtime).strftime("%Y-%m-%d %H:%M") if wc_files else "N/A",
        "source": datasets.get("worldcover", {}).get("source", "ESA / MPC"),
        "resolution": datasets.get("worldcover", {}).get("spatial_resolution", "10m"),
        "license": datasets.get("worldcover", {}).get("license", "CC BY 4.0")
    }

    # 3. OpenStreetMap
    osm_files = list(pune_dir.glob("pune_*.gpkg")) + list(pune_dir.glob("pune_osm_*.npz"))
    osm_connected = len(osm_files) > 0
    status_report["openstreetmap"] = {
        "name": datasets.get("openstreetmap", {}).get("name", "OpenStreetMap (OSM) Infrastructure & Spatial Features"),
        "status": "CONNECTED" if osm_connected else "NOT CONFIGURED",
        "file_count": len(osm_files),
        "files": [f.name for f in osm_files[:5]],
        "last_processed": datetime.fromtimestamp(osm_files[0].stat().st_mtime).strftime("%Y-%m-%d %H:%M") if osm_files else "N/A",
        "source": datasets.get("openstreetmap", {}).get("source", "OpenStreetMap contributors"),
        "resolution": datasets.get("openstreetmap", {}).get("spatial_resolution", "Vector"),
        "license": datasets.get("openstreetmap", {}).get("license", "ODbL 1.0")
    }

    # 4. Copernicus DEM
    dem_files = list(pune_dir.glob("copernicus_dem_*.tif")) + list(pune_dir.glob("copernicus_dem_*.npz")) + list(pune_dir.glob("dem_*.tif"))
    dem_connected = len(dem_files) > 0
    status_report["copernicus_dem"] = {
        "name": datasets.get("copernicus_dem", {}).get("name", "Copernicus Digital Elevation Model (GLO-30)"),
        "status": "CONNECTED" if dem_connected else "NOT CONFIGURED",
        "file_count": len(dem_files),
        "files": [f.name for f in dem_files[:5]],
        "last_processed": datetime.fromtimestamp(dem_files[0].stat().st_mtime).strftime("%Y-%m-%d %H:%M") if dem_files else "N/A",
        "source": datasets.get("copernicus_dem", {}).get("source", "ESA / MPC"),
        "resolution": datasets.get("copernicus_dem", {}).get("spatial_resolution", "30m"),
        "license": datasets.get("copernicus_dem", {}).get("license", "Open Data")
    }

    # 5. WorldPop
    wp_files = list(pune_dir.glob("worldpop_*.tif")) + list(pune_dir.glob("worldpop_*.npz")) + list(pune_dir.glob("*population*.tif"))
    wp_connected = len(wp_files) > 0
    status_report["worldpop"] = {
        "name": datasets.get("worldpop", {}).get("name", "WorldPop Gridded Population Density (India 2020 Constrained)"),
        "status": "CONNECTED" if wp_connected else "NOT CONFIGURED",
        "file_count": len(wp_files),
        "files": [f.name for f in wp_files[:5]],
        "last_processed": datetime.fromtimestamp(wp_files[0].stat().st_mtime).strftime("%Y-%m-%d %H:%M") if wp_files else "N/A",
        "source": datasets.get("worldpop", {}).get("source", "WorldPop / Univ. of Southampton"),
        "resolution": datasets.get("worldpop", {}).get("spatial_resolution", "100m"),
        "license": datasets.get("worldpop", {}).get("license", "CC BY 4.0")
    }

    return status_report

def get_live_model_status() -> Dict[str, str]:
    """Scans the checkpoints directory to report genuine model training status."""
    root = get_project_root()
    ae_ckpt1 = root / "UrbanGen_AI_Pune" / "checkpoints" / "best_autoencoder.pt"
    ae_ckpt2 = root / "experiments" / "autoencoder" / "checkpoints" / "best_autoencoder.pt"
    pune_ae = root / "pune_datasets" / "autoencoder_pune.pth"

    vae_ckpt1 = root / "UrbanGen_AI_Pune" / "checkpoints" / "best_vae.pt"
    vae_ckpt2 = root / "experiments" / "vae" / "checkpoints" / "best_vae.pt"
    pune_vae = root / "pune_datasets" / "vae_pune.pth"

    diff_ckpt = root / "experiments" / "diffusion" / "checkpoints" / "best_diffusion.pt"

    ae_trained = ae_ckpt1.exists() or ae_ckpt2.exists() or pune_ae.exists()
    vae_trained = vae_ckpt1.exists() or vae_ckpt2.exists() or pune_vae.exists()
    diff_trained = diff_ckpt.exists()

    return {
        "Autoencoder": "TRAINED" if ae_trained else "NOT TRAINED",
        "VAE": "TRAINED" if vae_trained else "NOT TRAINED",
        "Diffusion": "TRAINED" if diff_trained else "NOT TRAINED"
    }
