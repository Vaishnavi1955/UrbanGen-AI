import os
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from src.data.hls_loader import load_hls_raster

def extract_patches_from_raster(
    raster: np.ndarray,
    patch_size: Tuple[int, int] = (64, 64),
    stride: Optional[Tuple[int, int]] = None
) -> List[np.ndarray]:
    """
    Extracts non-overlapping (or strided) patches of shape (C, H_p, W_p) from raster (C, H, W).
    """
    if raster.ndim != 3:
        raise ValueError(f"Expected raster of shape (C, H, W), got {raster.shape}")

    c, h, w = raster.shape
    ph, pw = patch_size
    sh, sw = stride if stride is not None else patch_size

    patches = []
    for y in range(0, h - ph + 1, sh):
        for x in range(0, w - pw + 1, sw):
            patch = raster[:, y : y + ph, x : x + pw]
            # Check for non-empty / valid patch
            if not np.all(np.isnan(patch)) and not np.all(patch == 0):
                patches.append(patch.astype(np.float32))

    return patches

def save_patches(
    patches: List[np.ndarray],
    output_dir: Path,
    city_name: str,
    scene_id: str,
    metadata: Optional[Dict[str, Any]] = None
) -> List[Path]:
    """Saves patches as compressed NPZ or NPY files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for idx, patch in enumerate(patches):
        filename = f"{city_name}_{scene_id}_patch_{idx:05d}.npz"
        filepath = output_dir / filename
        patch_meta = {
            "city": city_name,
            "scene_id": scene_id,
            "patch_index": idx,
            "channels": patch.shape[0],
            "height": patch.shape[1],
            "width": patch.shape[2],
        }
        if metadata:
            patch_meta.update(metadata)

        np.savez_compressed(filepath, patch=patch, metadata=patch_meta)
        saved_paths.append(filepath)

    return saved_paths

def discover_available_patches(base_dir: Path) -> Dict[str, List[Path]]:
    """
    Scans `data/patches/` and `data/raw/hls/` for available patches and rasters.
    Returns categorized dictionary by split (train, validation, test, unassigned).
    """
    base_dir = Path(base_dir)
    splits = ["train", "validation", "test"]
    discovered = {s: [] for s in splits}
    discovered["raw"] = []
    discovered["all_patches"] = []

    # Check patch directories
    for s in splits:
        split_dir = base_dir / "patches" / s
        if split_dir.exists():
            files = list(split_dir.glob("*.npz")) + list(split_dir.glob("*.npy")) + list(split_dir.glob("*.tif"))
            discovered[s].extend(files)
            discovered["all_patches"].extend(files)

    # Check general patches dir
    patches_root = base_dir / "patches"
    if patches_root.exists():
        direct_files = list(patches_root.glob("*.npz")) + list(patches_root.glob("*.npy"))
        for f in direct_files:
            if f not in discovered["all_patches"]:
                discovered["all_patches"].append(f)

    # Check raw HLS directory
    raw_dir = base_dir / "raw" / "hls"
    if raw_dir.exists():
        raw_files = list(raw_dir.glob("*.tif")) + list(raw_dir.glob("*.tiff")) + list(raw_dir.glob("*.npz"))
        discovered["raw"].extend(raw_files)

    return discovered
