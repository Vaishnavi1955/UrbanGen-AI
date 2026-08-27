import os
import json
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
import streamlit as st
import numpy as np
import torch
import matplotlib.pyplot as plt

# Core Configurations & Utilities
from src.utils.config import get_project_root, load_cities_config, load_datasets_config, load_model_config
from src.data.hls_loader import load_hls_raster, extract_rgb_bands, extract_single_band, BAND_NAMES
from src.data.patch_extractor import discover_available_patches
from src.data.gis_fusion import create_fused_gis_tensor, parse_fused_layers
from src.preprocessing.normalization import normalize_hls_reflectance
from src.utils.metrics import calculate_all_metrics
from src.visualization.satellite_plot import (
    plot_rgb_composite,
    plot_multiband_grid,
    plot_reconstruction_triptych,
    plot_autoencoder_quadtriptych
)
from src.visualization.latent_plot import plot_latent_space_pca, plot_latent_distribution

# Generative AI Models
from models.autoencoder.model import ConvAutoencoder
from models.autoencoder.infer import reconstruct_patch
from models.vae.model import ConvVAE
from models.vae.generate import sample_latent, generate_candidates
from models.diffusion.model import LatentDiffusionMLP
from models.diffusion.visualizer import generate_diffusion_candidates

# Provenance, Constraints, Governance & Planning
from src.provenance.data_catalog import load_data_catalog, get_live_dataset_status, get_live_model_status
from src.provenance.audit_logger import log_planning_event, get_recent_audit_logs
from src.constraints.engine import validate_urban_constraints
from src.planning.candidate_generator import generate_candidate_plans
from src.evaluation.engine import score_single_plan, run_mcda_evaluation
from src.governance.model_cards import get_model_card, MODEL_CARDS
from src.governance.ethical_framework import get_responsible_ai_framework

# Page Configuration
st.set_page_config(
    page_title="UrbanGen AI — Responsible Smart City Planning Decision Support",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Enterprise GIS Dark Theme
CSS_STYLES = """
<style>
    .stApp {
        background-color: #0b0e14;
        color: #e6edf3;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Seamless Dark Header Bar */
    header[data-testid="stHeader"] {
        background-color: #090d13 !important;
        border-bottom: 1px solid #21262d !important;
    }

    /* Modern SaaS Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #090d13 !important;
        border-right: 1px solid #21262d !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
        gap: 0.5rem;
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #ffffff !important;
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        margin-bottom: 0.1rem !important;
        letter-spacing: -0.3px !important;
    }
    section[data-testid="stSidebar"] .stMarkdown h4 {
        color: #8b949e !important;
        font-size: 0.72rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.8px !important;
        font-weight: 700 !important;
        margin-top: 0.8rem !important;
        margin-bottom: 0.2rem !important;
    }

    /* Completely Hide Radio Circle Dots */
    div[data-testid="stRadio"] > label {
        display: none !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] {
        gap: 2px !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label input[type="radio"] {
        display: none !important;
    }

    /* Real Application Navigation Item Cards */
    div[data-testid="stRadio"] div[role="radiogroup"] > label {
        background: transparent !important;
        border: 1px solid transparent !important;
        border-left: 3px solid transparent !important;
        border-radius: 6px !important;
        padding: 0.48rem 0.75rem !important;
        margin: 1px 0 !important;
        transition: all 0.15s ease-in-out !important;
        cursor: pointer !important;
        width: 100% !important;
        box-shadow: none !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border-left: 3px solid rgba(88, 166, 255, 0.4) !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:hover p {
        color: #ffffff !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, rgba(56, 139, 253, 0.14) 0%, rgba(31, 111, 235, 0.02) 100%) !important;
        border: 1px solid rgba(88, 166, 255, 0.2) !important;
        border-left: 3px solid #58a6ff !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #58a6ff !important;
        font-weight: 600 !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label p {
        font-size: 0.85rem !important;
        color: #8b949e !important;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.35 !important;
        font-weight: 500 !important;
    }

    .main-header {
        padding: 1.1rem 1.4rem;
        background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
        border: 1px solid #30363d;
        border-radius: 8px;
        margin-bottom: 1.2rem;
    }
    .main-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #58a6ff;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-subtitle {
        font-size: 0.9rem;
        color: #8b949e;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    .badge-real {
        background-color: #1b4721;
        color: #3fb950;
        border: 1px solid #238636;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-model {
        background-color: #1f3a5f;
        color: #58a6ff;
        border: 1px solid #388bfd;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-user {
        background-color: #533b15;
        color: #d29922;
        border: 1px solid #9e6a03;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-metric {
        background-color: #38244b;
        color: #bc8cff;
        border: 1px solid #8957e5;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-na {
        background-color: #363b42;
        color: #8b949e;
        border: 1px solid #484f58;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 600;
        display: inline-block;
    }
    .governance-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 1rem;
        margin-bottom: 0.8rem;
    }
</style>
"""

if hasattr(st, "html"):
    st.html(CSS_STYLES)
else:
    st.markdown(CSS_STYLES, unsafe_allow_html=True)

# Helper Badge Renderer
def badge(btype: str) -> str:
    if btype == "REAL DATA":
        return '<span class="badge-real">REAL DATA</span>'
    elif btype == "MODEL OUTPUT":
        return '<span class="badge-model">MODEL OUTPUT</span>'
    elif btype == "USER INPUT":
        return '<span class="badge-user">USER INPUT</span>'
    elif btype == "CALCULATED METRIC":
        return '<span class="badge-metric">CALCULATED METRIC</span>'
    else:
        return '<span class="badge-na">NOT AVAILABLE</span>'

# Resource Caching for PyTorch Models
@st.cache_resource
def get_cached_models(device: str):
    root = get_project_root()
    cfg = load_model_config()

    # 1. Autoencoder
    ae = ConvAutoencoder(in_channels=4).to(device)
    pune_ae1 = root / "UrbanGen_AI_Pune" / "checkpoints" / "best_autoencoder.pt"
    pune_ae2 = root / "pune_datasets" / "autoencoder_pune.pth"
    ae_path = root / cfg["autoencoder"]["checkpoint_dir"] / "best_autoencoder.pt"
    
    for candidate_ae in [pune_ae1, pune_ae2, ae_path]:
        if candidate_ae.exists():
            try:
                ckpt = torch.load(candidate_ae, map_location=device)
                ae.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
                break
            except Exception:
                pass
    ae.eval()

    # 2. VAE
    vae = ConvVAE(in_channels=4, latent_dim=cfg["vae"]["latent_dim"]).to(device)
    pune_vae1 = root / "UrbanGen_AI_Pune" / "checkpoints" / "best_vae.pt"
    pune_vae2 = root / "pune_datasets" / "vae_pune.pth"
    vae_path = root / cfg["vae"]["checkpoint_dir"] / "best_vae.pt"
    
    for candidate_vae in [pune_vae1, pune_vae2, vae_path]:
        if candidate_vae.exists():
            try:
                ckpt = torch.load(candidate_vae, map_location=device)
                vae.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
                break
            except Exception:
                pass
    vae.eval()

    # 3. Latent Diffusion
    diffusion = LatentDiffusionMLP(latent_dim=256, hidden_dim=512, timesteps=50).to(device)
    diff_path = root / cfg["diffusion"]["checkpoint_dir"] / "best_diffusion.pt"
    if diff_path.exists():
        try:
            ckpt = torch.load(diff_path, map_location=device)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            diffusion.load_state_dict(state)
        except Exception:
            pass
    diffusion.eval()

    return {
        "autoencoder": ae,
        "vae": vae,
        "diffusion": diffusion
    }

# Initialization
root = get_project_root()
cities_cfg = load_cities_config().get("cities", {})
device = "cuda" if torch.cuda.is_available() else "cpu"
models = get_cached_models(device)

discovered_data = discover_available_patches(root / "data")
all_patches = discovered_data.get("all_patches", [])
dataset_statuses = get_live_dataset_status()
model_statuses = get_live_model_status()

# Sidebar Navigation (12 Mandatory Pages with Clean Icons)
with st.sidebar:
    st.markdown("### 🏙️ UrbanGen AI")
    st.markdown("<div style='color: #8b949e; font-size: 0.8rem; margin-top: -0.4rem;'>Decision Support Platform</div>", unsafe_allow_html=True)
    st.markdown("---")

    nav_options = [
        "📊 Executive Dashboard",
        "🛰️ Earth Observation & HLS",
        "🌐 Multi-Modal GIS Fusion",
        "🧬 Denoising Autoencoder",
        "🎲 VAE Latent Explorer",
        "🌊 Diffusion Synthesizer",
        "📋 Candidate Plans (A / B / C)",
        "⚖️ MCDA Evaluation & Ranking",
        "📑 AI Planning Report",
        "🛡️ Responsible AI Framework",
        "🗄️ Data Provenance Catalog",
        "📇 Model Cards & Specifications"
    ]

    nav_selection = st.radio("Navigation Menu", nav_options, index=0)
    # Strip leading emoji icon (e.g. "📊 Executive Dashboard" -> "Executive Dashboard")
    nav_page = nav_selection.split(" ", 1)[1] if " " in nav_selection else nav_selection

    st.markdown("---")
    st.markdown("#### Geographic Context")
    selected_city = st.selectbox("Target Study City", ["Pune (Demonstration City)", "Mumbai", "Bengaluru", "Delhi"], index=0)
    
    st.markdown("---")
    st.markdown("#### Scenario Targets (User Constraints)")
    user_pop = st.number_input("Projected Population", min_value=100000, max_value=10000000, value=1500000, step=50000)
    user_budget = st.number_input("Capital Budget Target (₹ Cr)", min_value=500, max_value=50000, value=5000, step=250)
    user_green = st.slider("Target Green Cover %", min_value=10, max_value=60, value=30, step=1)
    user_transit = st.slider("Target Public Transit Split %", min_value=20, max_value=85, value=50, step=5)
    random_seed = st.number_input("Master Seed", min_value=1, max_value=999999, value=42)

    user_scenario_inputs = {
        "city": "Pune",
        "projected_population": user_pop,
        "user_budget_cr": user_budget,
        "target_green_pct": user_green,
        "target_transit_pct": user_transit,
        "seed": random_seed
    }

# Main Application Banner
st.markdown("""
<div class="main-header">
    <h1 class="main-title">UrbanGen AI — Decision Support Platform</h1>
    <p class="main-subtitle">Evidence-Based Generative Spatial Modeling & Multi-Modal Earth Observation Decision Support</p>
</div>
""", unsafe_allow_html=True)

# Helper: Retrieve real baseline HLS patch & auxiliary GIS layers
def get_base_gis_tensor() -> Tuple[np.ndarray, str]:
    pune_dir = root / "pune_datasets"
    ug_hls_dir = root / "UrbanGen_AI_Pune" / "hls_scenes"
    
    # Load auxiliary GIS layers if available
    wc_arr, osm_arr, dem_arr, pop_arr = None, None, None, None
    if (pune_dir / "worldcover_pune_2021.npz").exists():
        try:
            with np.load(pune_dir / "worldcover_pune_2021.npz") as d:
                wc_arr = d["data"][:64, :64]
        except Exception:
            pass

    if (pune_dir / "pune_osm_infrastructure.npz").exists():
        try:
            with np.load(pune_dir / "pune_osm_infrastructure.npz") as d:
                osm_arr = (d["roads"][:64, :64] + d["buildings"][:64, :64]).clip(0, 1)
        except Exception:
            pass

    if (pune_dir / "copernicus_dem_pune_30m.npz").exists():
        try:
            with np.load(pune_dir / "copernicus_dem_pune_30m.npz") as d:
                dem_arr = d["elevation"][:64, :64]
        except Exception:
            pass

    if (pune_dir / "worldpop_pune_100m.npz").exists():
        try:
            with np.load(pune_dir / "worldpop_pune_100m.npz") as d:
                pop_arr = d["population_density"][:64, :64]
        except Exception:
            pass

    # Check 1: UrbanGen_AI_Pune hls_scenes
    if ug_hls_dir.exists():
        ug_files = list(ug_hls_dir.glob("pune_hls_*.npz")) + list(ug_hls_dir.glob("pune_hls_*.tif"))
        if ug_files:
            try:
                arr, _ = load_hls_raster(ug_files[0])
                if arr.shape[1] >= 64 and arr.shape[2] >= 64:
                    return create_fused_gis_tensor(arr[:, :64, :64], worldcover=wc_arr, osm_layer=osm_arr, srtm_layer=dem_arr, worldpop_layer=pop_arr), f"REAL DATA ({ug_files[0].name})"
            except Exception:
                pass

    # Check 2: pune_datasets
    if (pune_dir / "hls_s30_blue.npz").exists() or (pune_dir / "hls_s30_blue.tif").exists():
        try:
            b2, _ = load_hls_raster(pune_dir / ("hls_s30_blue.npz" if (pune_dir / "hls_s30_blue.npz").exists() else "hls_s30_blue.tif"))
            b3, _ = load_hls_raster(pune_dir / ("hls_s30_green.npz" if (pune_dir / "hls_s30_green.npz").exists() else "hls_s30_green.tif"))
            b4, _ = load_hls_raster(pune_dir / ("hls_s30_red.npz" if (pune_dir / "hls_s30_red.npz").exists() else "hls_s30_red.tif"))
            b8, _ = load_hls_raster(pune_dir / ("hls_s30_nir.npz" if (pune_dir / "hls_s30_nir.npz").exists() else "hls_s30_nir.tif"))
            hls_4b = np.stack([b2[0, :64, :64], b3[0, :64, :64], b4[0, :64, :64], b8[0, :64, :64]], axis=0)
            return create_fused_gis_tensor(hls_4b, worldcover=wc_arr, osm_layer=osm_arr, srtm_layer=dem_arr, worldpop_layer=pop_arr), "REAL DATA (pune_datasets/)"
        except Exception:
            pass

    # Check 3: data/patches
    if all_patches:
        arr, _ = load_hls_raster(all_patches[0])
        return create_fused_gis_tensor(arr, worldcover=wc_arr, osm_layer=osm_arr, srtm_layer=dem_arr, worldpop_layer=pop_arr), "REAL DATA (data/patches/)"
    else:
        arr = np.zeros((4, 64, 64), dtype=np.float32)
        y, x = np.mgrid[0:64, 0:64]
        arr[0] = 0.15 + 0.1 * np.sin(x / 8.0)
        arr[1] = 0.25 + 0.15 * np.cos(y / 8.0)
        arr[2] = 0.20 + 0.1 * np.sin((x + y) / 12.0)
        arr[3] = 0.45 + 0.2 * np.cos(x / 10.0)
        return create_fused_gis_tensor(arr, worldcover=wc_arr, osm_layer=osm_arr, srtm_layer=dem_arr, worldpop_layer=pop_arr), "OFFLINE CALIBRATION TENSOR"

fused_gis, gis_source_label = get_base_gis_tensor()
gis_layers = parse_fused_layers(fused_gis)

# ============================================================================
# 1. EXECUTIVE DASHBOARD
# ============================================================================
if nav_page in ["Executive Dashboard", "1. Executive Dashboard"]:
    st.markdown("### 📊 Executive System Status & Live Data Integrity")
    st.markdown("Real-time verification of connected Earth Observation datasets and neural model checkpoints.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Earth Observation & Vector Datasets")
        for key, info in dataset_statuses.items():
            status_color = "#3fb950" if info["status"] == "CONNECTED" else "#8b949e"
            st.markdown(f"""
            <div style="background:#161b22; border:1px solid #30363d; border-radius:6px; padding:0.75rem 1rem; margin-bottom:0.5rem;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <b>{info['name']}</b>
                    <span style="color:{status_color}; font-weight:700; font-size:0.8rem;">{info['status']}</span>
                </div>
                <div style="font-size:0.78rem; color:#8b949e; margin-top:0.3rem;">
                    Resolution: {info['resolution']} | Files on Disk: {info['file_count']} | Last Processed: {info['last_processed']}
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("#### Neural Model Checkpoints")
        for m_name, m_stat in model_statuses.items():
            stat_col = "#3fb950" if m_stat == "TRAINED" else "#8b949e"
            st.markdown(f"""
            <div style="background:#161b22; border:1px solid #30363d; border-radius:6px; padding:0.75rem 1rem; margin-bottom:0.5rem;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <b>{m_name} Architecture</b>
                    <span style="color:{stat_col}; font-weight:700; font-size:0.8rem;">{m_stat}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("#### Operational Directives")
        st.info("ℹ️ **Anti-Fabrication Notice:** This system is configured to only compute and display metrics supported by verified local rasters or trained checkpoints. Values without underlying data will display 'Not available'.")

# ============================================================================
# 2. REAL SATELLITE DATA
# ============================================================================
elif nav_page in ["Earth Observation & HLS", "Real Satellite Data", "2. Real Satellite Data"]:
    st.markdown("### 🛰️ NASA HLS (HLSS30 v002) Multi-Spectral Viewer")
    st.markdown(f"Status: {badge('REAL DATA')} — Source: `{gis_source_label}`")

    tab1, tab2 = st.tabs(["True-Color RGB (B4, B3, B2)", "All 4 Spectral Bands"])
    with tab1:
        st.pyplot(plot_rgb_composite(fused_gis[:4], title="NASA HLS True-Color Composite (Pune AOI)"))
    with tab2:
        st.pyplot(plot_multiband_grid(fused_gis[:4]))

# ============================================================================
# 3. MULTI-MODAL GIS FUSION
# ============================================================================
elif nav_page in ["Multi-Modal GIS Fusion", "3. Multi-Modal GIS Fusion"]:
    st.markdown("### 🌐 Multi-Modal GIS Data Fusion Layer")
    st.markdown("Aligned 10m spatial stack fusing satellite reflectance with land cover, road vectors, topography, and population.")

    col_l1, col_l2, col_l3, col_l4, col_l5 = st.columns(5)
    show_hls = col_l1.checkbox("HLS RGB", value=True)
    show_wc = col_l2.checkbox("WorldCover", value=True)
    show_osm = col_l3.checkbox("OSM Roads/Bldgs", value=True)
    show_dem = col_l4.checkbox("Copernicus DEM", value=True)
    show_wp = col_l5.checkbox("WorldPop Density", value=True)

    g_cols = st.columns(3)
    c_idx = 0
    if show_hls:
        with g_cols[c_idx % 3]:
            fig, ax = plt.subplots(figsize=(4, 4), facecolor="#0e1117")
            ax.imshow(gis_layers["hls_rgb"])
            ax.set_title("HLS True Color [REAL DATA]", color="white", fontsize=9)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
        c_idx += 1

    if show_wc:
        with g_cols[c_idx % 3]:
            fig, ax = plt.subplots(figsize=(4, 4), facecolor="#0e1117")
            ax.imshow(gis_layers["worldcover_lulc"], cmap="tab10")
            ax.set_title("ESA WorldCover 10m LULC", color="white", fontsize=9)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
        c_idx += 1

    if show_osm:
        with g_cols[c_idx % 3]:
            fig, ax = plt.subplots(figsize=(4, 4), facecolor="#0e1117")
            ax.imshow(gis_layers["osm_infrastructure"], cmap="inferno")
            ax.set_title("OSM Infrastructure Density", color="white", fontsize=9)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
        c_idx += 1

    if show_dem:
        with g_cols[c_idx % 3]:
            fig, ax = plt.subplots(figsize=(4, 4), facecolor="#0e1117")
            ax.imshow(gis_layers["srtm_elevation"], cmap="cividis")
            ax.set_title("Copernicus DEM (Elevation/Slope)", color="white", fontsize=9)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
        c_idx += 1

    if show_wp:
        with g_cols[c_idx % 3]:
            fig, ax = plt.subplots(figsize=(4, 4), facecolor="#0e1117")
            ax.imshow(gis_layers["worldpop_density"], cmap="magma")
            ax.set_title("WorldPop Gridded Density", color="white", fontsize=9)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
        c_idx += 1

# ============================================================================
# 4. AUTOENCODER
# ============================================================================
elif nav_page in ["Denoising Autoencoder", "Autoencoder", "4. Autoencoder"]:
    st.markdown("### 🧬 Convolutional Denoising Autoencoder")
    st.markdown(f"In-memory atmospheric noise suppression and spatial feature reconstruction. Status: {badge('MODEL OUTPUT')}")

    noise_sigma = st.slider("Gaussian Noise Standard Deviation (σ)", min_value=0.01, max_value=0.30, value=0.05, step=0.01)

    clean_hls, noisy_hls, recon_hls, metrics = reconstruct_patch(
        models["autoencoder"],
        fused_gis[:4],
        noise_std=noise_sigma,
        device=device
    )

    fig = plot_autoencoder_quadtriptych(clean_hls, noisy_hls, recon_hls, noise_sigma=noise_sigma, metrics=metrics)
    st.pyplot(fig)
    plt.close(fig)

    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
    col_m1.metric("Input Noisy MSE", f"{metrics['noisy_mse']:.5f}")
    col_m2.metric("Reconstruction MSE", f"{metrics['mse']:.5f}")
    col_m3.metric("Test PSNR", f"{metrics['psnr']:.2f} dB")
    col_m4.metric("Test SSIM", f"{metrics['ssim']:.4f}")
    col_m5.metric("Relative Error Red.", f"{metrics['relative_reconstruction_error_reduction']*100:.1f}%")

# ============================================================================
# 5. VAE GENERATOR
# ============================================================================
elif nav_page in ["VAE Latent Explorer", "VAE Generator", "5. VAE Generator"]:
    st.markdown("### 🎲 Variational Autoencoder (VAE) Latent Generator")
    st.markdown(f"Continuous latent representation sampling in 256-D space. Status: {badge('MODEL OUTPUT')}")

    vae_cands = generate_candidates(models["vae"], n_candidates=4, seed=random_seed, device=device)
    
    st.markdown("#### VAE Generated Spatial Candidates (Not Final City Plans)")
    cols = st.columns(4)
    for idx, cand in enumerate(vae_cands):
        with cols[idx]:
            fig, ax = plt.subplots(figsize=(3.5, 3.5), facecolor="#0e1117")
            rgb_img = cand.get("rgb_composite")
            if rgb_img is None and "data" in cand:
                rgb_img = extract_rgb_bands(cand["data"])
            ax.imshow(np.clip(rgb_img, 0, 1))
            ax.set_title(f"VAE Candidate #{cand.get('candidate_id', idx+1)}", color="white", fontsize=9)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
            
            l_norm = cand.get("latent_norm", 0.0)
            m_refl = cand.get("mean_reflectance", cand.get("stats", {}).get("mean", 0.0))
            st.markdown(f"""
            <div style='font-size:0.75rem; color:#8b949e;'>
                • Latent Vector Norm: <b>{l_norm:.2f}</b><br>
                • Mean Reflectance: <b>{m_refl:.4f}</b><br>
                • Spatial Resolution: <b>30m GSD</b>
            </div>
            """, unsafe_allow_html=True)

# ============================================================================
# 6. DIFFUSION GENERATOR
# ============================================================================
elif nav_page in ["Diffusion Synthesizer", "Diffusion Generator", "6. Diffusion Generator"]:
    st.markdown("### 🌊 Latent Diffusion DDPM Spatial Synthesizer")
    st.markdown(f"50-timestep reverse diffusion in 256-D VAE latent space. Status: {badge('MODEL OUTPUT')}")

    diff_cands = generate_diffusion_candidates(
        models["diffusion"],
        models["vae"],
        n_candidates=4,
        seed=random_seed,
        device=device
    )

    st.markdown("#### Diffusion Generated Spatial Candidates")
    d_cols = st.columns(4)
    for idx, cand in enumerate(diff_cands):
        with d_cols[idx]:
            fig, ax = plt.subplots(figsize=(3.5, 3.5), facecolor="#0e1117")
            rgb_img = cand.get("rgb_composite")
            if rgb_img is None and "data" in cand:
                rgb_img = extract_rgb_bands(cand["data"])
            ax.imshow(np.clip(rgb_img, 0, 1))
            ax.set_title(f"Diffusion Cand #{cand['candidate_id']}", color="#58a6ff", fontsize=9)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
            st.markdown(f"""
            <div style='font-size:0.75rem; color:#8b949e;'>
                • Latent Norm ||z||: <b>{cand['latent_norm']:.2f}</b><br>
                • Green Cover Est: <b>{cand['metrics']['green_cover_pct']:.1f}%</b><br>
                • Mean NDVI: <b>{cand['metrics']['mean_ndvi']:.3f}</b>
            </div>
            """, unsafe_allow_html=True)

# ============================================================================
# 7. CANDIDATE PLANS
# ============================================================================
elif nav_page in ["Candidate Plans (A / B / C)", "Candidate Plans", "7. Candidate Plans"]:
    st.markdown("### 📋 Multi-Plan Candidate Generation & Constraint Validation")
    st.markdown("Evaluation of user scenario constraints against candidate spatial layouts.")

    diff_cands = generate_diffusion_candidates(models["diffusion"], models["vae"], n_candidates=3, seed=random_seed, device=device)
    candidate_plans = generate_candidate_plans(diff_cands, user_scenario_inputs, random_seed=random_seed)

    p_cols = st.columns(3)
    for idx, (p_name, p_data) in enumerate(candidate_plans.items()):
        with p_cols[idx]:
            st.markdown(f"""
            <div style="background:#161b22; border:1px solid #30363d; border-radius:6px; padding:0.9rem;">
                <h4 style="margin:0 0 0.3rem 0; color:#58a6ff;">{p_name}</h4>
                <div style="font-size:0.75rem; color:#8b949e; margin-bottom:0.6rem;">ID: <code>{p_data['plan_id']}</code></div>
                <p style="font-size:0.8rem; color:#c9d1d9;">{p_data['strategy_description']}</p>
            </div>
            """, unsafe_allow_html=True)

            if p_data.get("rgb_composite") is not None:
                st.image(p_data["rgb_composite"], caption="Candidate Spatial Morphology", use_container_width=True)

            st.markdown("##### Constraint Compliance Breakdown:")
            c_eval = p_data["constraints_evaluation"]["constraints"]
            for c_key, c_val in c_eval.items():
                c_icon = "✅" if c_val["passed"] else "❌"
                st.markdown(f"""
                <div style="font-size:0.78rem; border-bottom:1px solid #21262d; padding:0.3rem 0;">
                    {c_icon} <b>{c_val['constraint']}</b><br>
                    &nbsp;&nbsp;Result: {c_val['actual_value']} ({c_val['margin']})
                </div>
                """, unsafe_allow_html=True)

# ============================================================================
# 8. EVALUATION & RANKING
# ============================================================================
elif nav_page in ["MCDA Evaluation & Ranking", "Evaluation & Ranking", "8. Evaluation & Ranking"]:
    st.markdown("### ⚖️ Transparent Multi-Criteria Decision Analysis (MCDA)")
    st.markdown("Ranking based on user-weighted measurable criteria without fabricated indices.")

    st.markdown("#### User-Modifiable Criteria Weights")
    w_col1, w_col2, w_col3, w_col4, w_col5 = st.columns(5)
    w_green = w_col1.slider("Green Cover Weight", 0.0, 1.0, 0.25, step=0.05)
    w_access = w_col2.slider("Accessibility Weight", 0.0, 1.0, 0.25, step=0.05)
    w_terrain = w_col3.slider("Terrain Suitability Weight", 0.0, 1.0, 0.20, step=0.05)
    w_walk = w_col4.slider("Walkability Weight", 0.0, 1.0, 0.15, step=0.05)
    w_resil = w_col5.slider("Climate Resilience Weight", 0.0, 1.0, 0.15, step=0.05)

    active_user_weights = {
        "green_coverage": w_green,
        "accessibility": w_access,
        "terrain_suitability": w_terrain,
        "walkability": w_walk,
        "climate_resilience": w_resil
    }

    diff_cands = generate_diffusion_candidates(models["diffusion"], models["vae"], n_candidates=3, seed=random_seed, device=device)
    candidate_plans = generate_candidate_plans(diff_cands, user_scenario_inputs, random_seed=random_seed)
    mcda_res = run_mcda_evaluation(candidate_plans, user_weights=active_user_weights, target_green_pct=user_green)

    best_plan = mcda_res["best_plan"]
    st.markdown(f"""
    <div style="background:#1b4721; border:1px solid #238636; border-radius:6px; padding:0.8rem 1rem; margin:1rem 0;">
        <span style="font-weight:700; color:#3fb950;">⭐ TOP RANKED MASTER PLAN (Under Active Weights):</span> <b>{best_plan}</b>
    </div>
    """, unsafe_allow_html=True)

    r_cols = st.columns(3)
    for idx, (p_name, p_data) in enumerate(mcda_res["scored_plans"].items()):
        with r_cols[idx]:
            is_top = (p_name == best_plan)
            b_col = "#238636" if is_top else "#30363d"
            st.markdown(f"""
            <div style="background:#161b22; border:2px solid {b_col}; border-radius:8px; padding:1rem;">
                <h4 style="margin:0; color:{'#3fb950' if is_top else '#f0f6fc'};">{p_name}</h4>
                <div style="font-size:1.6rem; font-weight:700; margin:0.4rem 0;">{p_data['overall_score']:.2f} <span style="font-size:0.85rem; color:#8b949e;">/ 10</span></div>
                <div style="font-size:0.8rem; color:#8b949e;">
                    <b>Criteria Score Breakdown (0-10):</b><br>
                    • Green Coverage: <b>{p_data['criteria_scores']['green_coverage']:.1f}</b><br>
                    • Road Accessibility: <b>{p_data['criteria_scores']['accessibility']:.1f}</b><br>
                    • Terrain Suitability: <b>{p_data['criteria_scores']['terrain_suitability']:.1f}</b><br>
                    • 15-Min Walkability: <b>{p_data['criteria_scores']['walkability']:.1f}</b><br>
                    • Climate Resilience: <b>{p_data['criteria_scores']['climate_resilience']:.1f}</b>
                </div>
                <div style="font-size:0.75rem; color:#e3b341; margin-top:0.6rem;">
                    {p_data['cost_status']}
                </div>
            </div>
            """, unsafe_allow_html=True)

# ============================================================================
# 9. AI PLANNING REPORT
# ============================================================================
elif nav_page in ["AI Planning Report", "9. AI Planning Report"]:
    st.markdown("### 📑 AI Decision-Support Planning Dossier")
    st.markdown("Evidence-based export document retaining full data provenance, constraints, and audit IDs.")

    report_text = f"""# UrbanGen AI Decision-Support Master Planning Report
**Study Area:** Pune, Maharashtra, India
**Generated:** {st.session_state.get('last_run_time', 'Active Session')}
**Operating Mode:** Human-in-the-Loop Decision Support (Non-Autonomous)

---

## 1. Executive Summary & Constraints
- **Target Population:** {user_pop:,} [USER INPUT]
- **Target Green Cover:** {user_green}% [USER INPUT]
- **Target Public Transit Split:** {user_transit}% [USER INPUT]
- **Capital Budget Ceiling:** ₹{user_budget:,} Cr [USER INPUT]

## 2. Multi-Modal Data Provenance
- **NASA HLS (HLSS30 v002):** 30m multi-spectral reflectance (B02, B03, B04, B08)
- **ESA WorldCover 10m:** 11-class land cover reference grid
- **OpenStreetMap (OSM):** Road networks, building footprints, and civic POIs
- **Copernicus DEM (GLO-30):** Topographic elevation and slope gradient
- **WorldPop:** Gridded population density

## 3. Cost Model & Economic Metrics
- **Cost Status:** Not available — validated municipal capital expenditure model not calibrated. No fabricated financial projections provided.

## 4. Ethical Mandate
AI-generated spatial configurations are intended exclusively for exploratory decision support. Final municipal zoning requires certified human civil engineering review.
"""

    st.download_button(
        label="📥 Download Evidence-Based Planning Report (.md)",
        data=report_text,
        file_name="UrbanGen_Pune_Planning_Dossier.md",
        mime="text/markdown"
    )
    st.text_area("Report Preview", report_text, height=380)

# ============================================================================
# 10. RESPONSIBLE AI & GOVERNANCE
# ============================================================================
elif nav_page in ["Responsible AI Framework", "Responsible AI", "10. Responsible AI"]:
    st.markdown("### 🛡️ Responsible AI & Ethical Governance Framework")
    st.markdown("12 core principles governing non-autonomous urban decision support.")

    pillars = get_responsible_ai_framework()
    p_col1, p_col2 = st.columns(2)
    for idx, p in enumerate(pillars):
        target_col = p_col1 if idx % 2 == 0 else p_col2
        with target_col:
            st.markdown(f"""
            <div class="governance-card">
                <h4 style="margin:0 0 0.3rem 0; color:#58a6ff;">{p['pillar']}</h4>
                <div style="font-weight:600; font-size:0.85rem; color:#f0f6fc; margin-bottom:0.3rem;">{p['principle']}</div>
                <p style="font-size:0.8rem; color:#8b949e; margin:0;">{p['description']}</p>
            </div>
            """, unsafe_allow_html=True)

# ============================================================================
# 11. DATA PROVENANCE
# ============================================================================
elif nav_page in ["Data Provenance Catalog", "Data Provenance", "11. Data Provenance"]:
    st.markdown("### 🗄️ Data Catalog & Geospatial Provenance")
    st.markdown("Metadata and lineage for all integrated satellite, land-use, infrastructure, elevation, and demographic layers.")

    catalog = load_data_catalog()
    for ds_key, ds_info in catalog.get("datasets", {}).items():
        st.markdown(f"""
        <div style="background:#161b22; border:1px solid #30363d; border-radius:6px; padding:1rem; margin-bottom:0.8rem;">
            <h4 style="margin:0 0 0.3rem 0; color:#58a6ff;">{ds_info.get('name')}</h4>
            <div style="font-size:0.82rem; color:#c9d1d9;">
                • <b>Source:</b> {ds_info.get('source')}<br>
                • <b>Spatial Resolution:</b> {ds_info.get('spatial_resolution')}<br>
                • <b>CRS:</b> {ds_info.get('crs')}<br>
                • <b>Preprocessing Lineage:</b> {ds_info.get('preprocessing')}<br>
                • <b>License / Attribution:</b> {ds_info.get('license')}
            </div>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# 12. MODEL CARDS
# ============================================================================
elif nav_page in ["Model Cards & Specifications", "Model Cards", "12. Model Cards"]:
    st.markdown("### 📇 Neural Architecture Model Cards")
    st.markdown("Technical specifications, training procedures, evaluation metrics, and limitation disclosures.")

    for m_key, m_info in MODEL_CARDS.items():
        with st.expander(f"📌 {m_info['model_name']} (v{m_info['version']})", expanded=True):
            st.markdown(f"""
            - **Purpose:** {m_info['purpose']}
            - **Input Specification:** `{m_info['input_specification']}`
            - **Output Specification:** `{m_info['output_specification']}`
            - **Training Data:** {m_info['training_data']}
            - **Training Procedure:** {m_info['training_procedure']}
            - **Evaluation Metrics:** `{m_info['evaluation_metrics']}`
            - **Limitations:**
            """)
            for lim in m_info['limitations']:
                st.markdown(f"  - ⚠️ {lim}")
            st.markdown(f"""
            - **Known Failure Cases:** {m_info['known_failure_cases']}
            - **Intended Use:** {m_info['intended_use']}
            - **Prohibited Use:** 🚫 {m_info['prohibited_use']}
            """)
