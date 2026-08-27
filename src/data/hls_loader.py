import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

# Optional rasterio import, fallback to tifffile or numpy
try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    import tifffile
    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False

from PIL import Image
from src.preprocessing.normalization import normalize_hls_reflectance

# Standard band index mappings: B2=0, B3=1, B4=2, B8=3
BAND_NAMES = ["B2", "B3", "B4", "B8"]
BAND_INDICES = {"B2": 0, "B3": 1, "B4": 2, "B8": 3}

def parse_hls_filename_metadata(filename: str) -> Dict[str, Any]:
    """
    Parses standard NASA HLS filename format:
    e.g. HLS.S30.T43QDA.2023245T053641.v2.0.B04.tif or composite files
    """
    meta = {
        "filename": Path(filename).name,
        "product": "HLS.S30.v2.0",
        "tile": "Unknown",
        "date": "Unknown",
        "time": "Unknown",
        "resolution": "30m",
        "crs": "UTM (WGS84)",
        "cloud_coverage": "N/A"
    }
    
    name = Path(filename).stem
    parts = name.split(".")
    for part in parts:
        if part.startswith("T") and len(part) == 6:
            meta["tile"] = part
        elif re.match(r"^\d{7}T\d{6}$", part):
            # DOY format e.g. 2023245T053641
            year = part[:4]
            doy = part[4:7]
            time = part[8:]
            meta["date"] = f"Year {year}, Day {doy}"
            meta["time"] = f"{time[:2]}:{time[2:4]}:{time[4:6]} UTC"
        elif re.match(r"^\d{4}-\d{2}-\d{2}$", part):
            meta["date"] = part
            
    return meta

def load_hls_raster(file_path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Loads an HLS raster (GeoTIFF, NPY, or NPZ) and returns:
    - data array: shape (C, H, W) normalized to [0.0, 1.0]
    - metadata dictionary
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    metadata = parse_hls_filename_metadata(file_path.name)

    suffix = file_path.suffix.lower()
    if suffix in [".npy", ".npz"]:
        if suffix == ".npy":
            arr = np.load(file_path)
        else:
            with np.load(file_path) as data:
                if "data" in data:
                    arr = data["data"]
                elif "patch" in data:
                    arr = data["patch"]
                else:
                    arr = data[data.files[0]]
                if "metadata" in data:
                    stored_meta = data["metadata"].item()
                    if isinstance(stored_meta, dict):
                        metadata.update(stored_meta)

        # Ensure (C, H, W)
        if arr.ndim == 3 and arr.shape[2] == 4 and arr.shape[0] != 4:
            arr = np.transpose(arr, (2, 0, 1))
        elif arr.ndim == 2:
            arr = np.expand_dims(arr, 0)

        arr = normalize_hls_reflectance(arr)
        return arr, metadata

    elif suffix in [".tif", ".tiff"]:
        if HAS_RASTERIO:
            with rasterio.open(file_path) as src:
                arr = src.read()  # (C, H, W)
                metadata["crs"] = str(src.crs) if src.crs else "UTM (WGS84)"
                metadata["transform"] = src.transform
                metadata["resolution"] = f"{abs(src.res[0]):.0f}m"
                if src.tags():
                    tags = src.tags()
                    if "CLOUD_COVERAGE" in tags:
                        metadata["cloud_coverage"] = tags["CLOUD_COVERAGE"]
        elif HAS_TIFFFILE:
            arr = tifffile.imread(str(file_path))
            if arr.ndim == 3 and arr.shape[2] in [3, 4] and arr.shape[0] not in [3, 4]:
                arr = np.transpose(arr, (2, 0, 1))
            elif arr.ndim == 2:
                arr = np.expand_dims(arr, 0)
        else:
            # Fallback to PIL
            img = Image.open(file_path)
            arr = np.array(img)
            if arr.ndim == 3:
                arr = np.transpose(arr, (2, 0, 1))
            else:
                arr = np.expand_dims(arr, 0)

        arr = normalize_hls_reflectance(arr)
        return arr, metadata
    else:
        raise ValueError(f"Unsupported file extension: {suffix}")

def extract_rgb_bands(hls_array: np.ndarray) -> np.ndarray:
    """
    Extracts True Color RGB representation:
    B4 (Red, index 2) -> R
    B3 (Green, index 1) -> G
    B2 (Blue, index 0) -> B
    Returns array shape (H, W, 3) in [0.0, 1.0].
    """
    if hls_array.ndim != 3:
        raise ValueError(f"Expected 3D array (C, H, W), got {hls_array.shape}")

    c, h, w = hls_array.shape
    if c >= 4:
        # 4-band order: [B2, B3, B4, B8]
        b = hls_array[0]
        g = hls_array[1]
        r = hls_array[2]
    elif c == 3:
        # Assuming standard [B4, B3, B2] or [R, G, B]
        r = hls_array[0]
        g = hls_array[1]
        b = hls_array[2]
    elif c == 1:
        r = g = b = hls_array[0]
    else:
        raise ValueError(f"Unexpected number of channels: {c}")

    rgb = np.stack([r, g, b], axis=-1)
    # Visual dynamic range enhancement (1-99% stretch)
    r_min, r_max = float(np.percentile(rgb, 1)), float(np.percentile(rgb, 99))
    if r_max - r_min > 1e-4:
        rgb_disp = (rgb - r_min) / (r_max - r_min)
        return np.clip(rgb_disp, 0.0, 1.0)
    return np.clip(rgb, 0.0, 1.0)

def extract_single_band(hls_array: np.ndarray, band_name: str) -> np.ndarray:
    """
    Extracts a specific band (B2, B3, B4, B8) from an HLS array (C, H, W).
    Returns 2D array (H, W).
    """
    if band_name not in BAND_INDICES:
        raise ValueError(f"Unknown band name: {band_name}. Expected one of {BAND_NAMES}")
    idx = BAND_INDICES[band_name]
    if idx >= hls_array.shape[0]:
        raise IndexError(f"Band index {idx} ({band_name}) exceeds available channels ({hls_array.shape[0]})")
    return hls_array[idx]
