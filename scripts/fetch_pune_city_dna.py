"""
================================================================================
PUNE CITY UNDERSTANDING — Dataset Fetcher + Autoencoder / VAE ("City DNA")
================================================================================
PART A — Downloads the 5 datasets for Pune:
  1. HLS S30        -> physical appearance (Blue/Green/Red/NIR bands)
  2. ESA WorldCover  -> land-use meaning (building/tree/water/cropland/grassland)
  3. OpenStreetMap   -> actual infrastructure (roads/buildings/hospitals/parks)
  4. Copernicus DEM  -> terrain/elevation/slope (SRTM-successor, same resolution)
  5. WorldPop        -> population density

PART B — Fuses all 5 into one aligned multi-channel "City Stack" (10m grid),
  cuts it into training patches, and trains BOTH:
  - ConvAutoencoder : deterministic compressed "City DNA" vector per patch
  - ConvVAE         : probabilistic latent space (smooth, sample/interpolate-able)
================================================================================
"""

import os
import glob
import json
import numpy as np
import requests
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge as rio_merge
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from shapely.geometry import box
import geopandas as gpd
import osmnx as ox
from pystac_client import Client
import planetary_computer as pc

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

# ------------------------------------------------------------------------
# 0. AREA OF INTEREST — Pune city (tune this for a tighter/wider study area)
# ------------------------------------------------------------------------
PUNE_BBOX = {"west": 73.75, "south": 18.42, "east": 73.95, "north": 18.62}
BBOX_LIST = [PUNE_BBOX["west"], PUNE_BBOX["south"], PUNE_BBOX["east"], PUNE_BBOX["north"]]
AOI_GEOM = box(*BBOX_LIST)

OUT_DIR = "pune_datasets"
os.makedirs(OUT_DIR, exist_ok=True)

MPC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def _mpc_catalog():
    return Client.open(MPC_STAC_URL, modifier=pc.sign_inplace)


def _save_band(href, out_path):
    with rasterio.open(href) as src:
        data = src.read(1)
        profile = src.profile
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)
    print(f"  saved -> {out_path}")


# ------------------------------------------------------------------------
# 1. HLS S30 — physical appearance (via Planetary Computer)
# ------------------------------------------------------------------------
def fetch_hls_s30(date_range="2024-01-01/2024-03-31", max_cloud=20):
    print("\n[1/5] HLS S30 — satellite reflectance (Blue/Green/Red/NIR)")
    catalog = _mpc_catalog()
    search = catalog.search(
        collections=["hls2-s30"],
        bbox=BBOX_LIST,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = list(search.items())
    print(f"  found {len(items)} scenes with <{max_cloud}% cloud cover")
    if not items:
        print("  no clear scenes in this window — widen date_range")
        return None

    item = items[0]  # clearest / first match; sort by eo:cloud_cover for best pick
    band_map = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir"}
    for band_id, name in band_map.items():
        href = item.assets[band_id].href
        _save_band(href, f"{OUT_DIR}/hls_s30_{name}.tif")
    return item


# ------------------------------------------------------------------------
# 2. ESA WorldCover — land-use meaning (via Planetary Computer)
# ------------------------------------------------------------------------
def fetch_worldcover():
    print("\n[2/5] ESA WorldCover — land-use classes (10m)")
    catalog = _mpc_catalog()
    search = catalog.search(collections=["esa-worldcover"], bbox=BBOX_LIST)
    items = list(search.items())
    print(f"  found {len(items)} tiles covering the AOI")
    for item in items:
        href = item.assets["map"].href
        _save_band(href, f"{OUT_DIR}/worldcover_{item.id}.tif")


# ------------------------------------------------------------------------
# 3. OpenStreetMap — actual infrastructure (via OSMnx / Overpass)
# ------------------------------------------------------------------------
def fetch_osm():
    print("\n[3/5] OpenStreetMap — roads, buildings, POIs")
    bbox = tuple(BBOX_LIST)

    print("  roads...")
    roads = ox.graph_from_bbox(bbox, network_type="all")
    ox.save_graph_geopackage(roads, filepath=f"{OUT_DIR}/pune_roads.gpkg")

    print("  buildings...")
    buildings = ox.features_from_bbox(bbox, tags={"building": True})
    buildings.to_file(f"{OUT_DIR}/pune_buildings.gpkg", driver="GPKG")

    print("  POIs (hospitals, schools, parks, railways)...")
    tags = {"amenity": ["hospital", "school"], "leisure": "park", "railway": True}
    pois = ox.features_from_bbox(bbox, tags=tags)
    pois.to_file(f"{OUT_DIR}/pune_pois.gpkg", driver="GPKG")
    print(f"  saved -> {OUT_DIR}/pune_roads.gpkg, pune_buildings.gpkg, pune_pois.gpkg")


# ------------------------------------------------------------------------
# 4. Copernicus DEM (GLO-30) — terrain/elevation, SRTM-equivalent resolution
# ------------------------------------------------------------------------
def fetch_dem():
    print("\n[4/5] Copernicus DEM GLO-30 — elevation/terrain")
    catalog = _mpc_catalog()
    search = catalog.search(collections=["cop-dem-glo-30"], bbox=BBOX_LIST)
    items = list(search.items())
    print(f"  found {len(items)} tiles covering the AOI")
    for item in items:
        href = item.assets["data"].href
        _save_band(href, f"{OUT_DIR}/dem_{item.id}.tif")


# ------------------------------------------------------------------------
# 5. WorldPop — population density
# ------------------------------------------------------------------------
def fetch_worldpop(clip_to_pune=True):
    print("\n[5/5] WorldPop — population density (India, 2020, 100m, constrained)")
    url = (
        "https://data.worldpop.org/GIS/Population/"
        "Global_2000_2020_Constrained/2020/BSGM/IND/ind_ppp_2020_constrained.tif"
    )
    india_path = f"{OUT_DIR}/india_population_2020.tif"
    if not os.path.exists(india_path):
        print("  downloading India raster (large, whole country, one-time)...")
        r = requests.get(url, stream=True, timeout=120)
        r.raise_for_status()
        with open(india_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        print(f"  saved -> {india_path}")
    else:
        print(f"  already downloaded -> {india_path}")

    if clip_to_pune:
        print("  clipping to Pune bbox...")
        with rasterio.open(india_path) as src:
            out_image, out_transform = mask(src, [AOI_GEOM], crop=True)
            out_meta = src.meta.copy()
        out_meta.update({
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "transform": out_transform,
        })
        pune_path = f"{OUT_DIR}/pune_population_2020.tif"
        with rasterio.open(pune_path, "w", **out_meta) as dst:
            dst.write(out_image)
        print(f"  saved -> {pune_path}")


# ============================================================================
# PART B, STEP 1 — FUSE ALL 5 DATASETS INTO ONE ALIGNED "CITY STACK"
# ============================================================================
WORLDCOVER_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
WORLDCOVER_NAMES = {
    10: "tree_cover", 20: "shrubland", 30: "grassland", 40: "cropland",
    50: "built_up", 60: "bare_sparse_veg", 70: "snow_ice", 80: "water",
    90: "herbaceous_wetland", 95: "mangroves", 100: "moss_lichen",
}


def _reference_grid():
    tiles = sorted(glob.glob(f"{OUT_DIR}/worldcover_*v200*.tif"))
    if not tiles:
        tiles = sorted(glob.glob(f"{OUT_DIR}/worldcover_*.tif"))
    if not tiles:
        raise FileNotFoundError("No WorldCover tiles found — run fetch_worldcover() first.")

    if len(tiles) == 1:
        with rasterio.open(tiles[0]) as src:
            data = src.read(1)
            transform, crs, dtype = src.transform, src.crs, src.dtypes[0]
    else:
        srcs = [rasterio.open(t) for t in tiles]
        mosaic, transform = rio_merge(srcs)
        data = mosaic[0]
        crs, dtype = srcs[0].crs, srcs[0].dtypes[0]
        for s in srcs:
            s.close()

    with rasterio.io.MemoryFile() as memfile:
        profile = {
            "driver": "GTiff", "height": data.shape[0], "width": data.shape[1],
            "count": 1, "dtype": dtype, "crs": crs, "transform": transform,
        }
        with memfile.open(**profile) as tmp:
            tmp.write(data, 1)
            out_image, out_transform = mask(tmp, [AOI_GEOM], crop=True)

    return {
        "worldcover": out_image[0], "transform": out_transform, "crs": crs,
        "height": out_image.shape[1], "width": out_image.shape[2],
    }


def _reproject_to_ref(src_path, ref, resampling=Resampling.bilinear, band=1):
    with rasterio.open(src_path) as src:
        dst = np.zeros((ref["height"], ref["width"]), dtype=np.float32)
        reproject(
            source=rasterio.band(src, band), destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=ref["transform"], dst_crs=ref["crs"],
            resampling=resampling,
        )
    return dst


def _rasterize_vector(gdf, ref, buffer_deg=0.0):
    if gdf is None or len(gdf) == 0:
        return np.zeros((ref["height"], ref["width"]), dtype=np.float32)
    geoms = gdf.geometry.buffer(buffer_deg) if buffer_deg > 0 else gdf.geometry
    shapes = [(geom, 1) for geom in geoms if geom is not None and not geom.is_empty]
    if not shapes:
        return np.zeros((ref["height"], ref["width"]), dtype=np.float32)
    return rasterize(
        shapes, out_shape=(ref["height"], ref["width"]), transform=ref["transform"],
        fill=0, all_touched=True, dtype="float32",
    )


def build_city_stack():
    print("\n[STACK] Building the unified multi-channel city representation...")
    ref = _reference_grid()
    H, W = ref["height"], ref["width"]
    channels, names = [], []

    # --- HLS S30 reflectance + NDVI -------------------------------------
    for name in ["blue", "green", "red", "nir"]:
        path = f"{OUT_DIR}/hls_s30_{name}.tif"
        if os.path.exists(path):
            channels.append(_reproject_to_ref(path, ref)); names.append(f"hls_{name}")
    if "hls_red" in names and "hls_nir" in names:
        red, nir = channels[names.index("hls_red")], channels[names.index("hls_nir")]
        channels.append((nir - red) / (nir + red + 1e-6)); names.append("ndvi")

    # --- ESA WorldCover, one-hot per class ------------------------------
    wc = ref["worldcover"]
    for cls in WORLDCOVER_CLASSES:
        channels.append((wc == cls).astype(np.float32))
        names.append(f"wc_{WORLDCOVER_NAMES[cls]}")

    # --- Copernicus DEM (elevation) -------------------------------------
    dem_tiles = glob.glob(f"{OUT_DIR}/dem_*.tif")
    if dem_tiles:
        channels.append(_reproject_to_ref(dem_tiles[0], ref)); names.append("elevation")

    # --- WorldPop (log-scaled population density) -----------------------
    pop_path = f"{OUT_DIR}/pune_population_2020.tif"
    if os.path.exists(pop_path):
        pop = _reproject_to_ref(pop_path, ref)
        channels.append(np.log1p(np.clip(pop, 0, None))); names.append("population_log")

    # --- OpenStreetMap layers, rasterized --------------------------------
    try:
        roads = gpd.read_file(f"{OUT_DIR}/pune_roads.gpkg", layer="edges")
        channels.append(_rasterize_vector(roads, ref)); names.append("osm_roads")
    except Exception as e:
        print(f"  (skipping OSM roads: {e})")

    try:
        buildings = gpd.read_file(f"{OUT_DIR}/pune_buildings.gpkg")
        channels.append(_rasterize_vector(buildings, ref)); names.append("osm_buildings")
    except Exception as e:
        print(f"  (skipping OSM buildings: {e})")

    try:
        pois = gpd.read_file(f"{OUT_DIR}/pune_pois.gpkg")
        if "amenity" in pois.columns:
            for tag in ["hospital", "school"]:
                subset = pois[pois["amenity"] == tag]
                channels.append(_rasterize_vector(subset, ref, buffer_deg=0.0005))
                names.append(f"osm_{tag}")
        if "leisure" in pois.columns:
            channels.append(_rasterize_vector(pois[pois["leisure"] == "park"], ref))
            names.append("osm_park")
        if "railway" in pois.columns:
            channels.append(_rasterize_vector(pois[pois["railway"].notna()], ref, buffer_deg=0.0002))
            names.append("osm_railway")
    except Exception as e:
        print(f"  (skipping OSM POIs: {e})")

    stack = np.stack(channels, axis=0).astype(np.float32)

    # Robust min-max normalization
    stats = {}
    norm_stack = np.zeros_like(stack)
    for i, name in enumerate(names):
        band = stack[i]
        lo, hi = np.nanpercentile(band, 1), np.nanpercentile(band, 99)
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        norm_stack[i] = np.clip((band - lo) / (hi - lo), 0, 1)
        stats[name] = {"p1": float(lo), "p99": float(hi)}

    out_tif = f"{OUT_DIR}/city_stack.tif"
    profile = {
        "driver": "GTiff", "height": H, "width": W, "count": len(names),
        "dtype": "float32", "crs": ref["crs"], "transform": ref["transform"],
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        for i in range(len(names)):
            dst.write(norm_stack[i], i + 1)
            dst.set_band_description(i + 1, names[i])

    with open(f"{OUT_DIR}/city_stack_channels.json", "w") as f:
        json.dump({"channels": names, "stats": stats, "shape": list(norm_stack.shape)}, f, indent=2)

    print(f"  {len(names)} channels stacked -> {out_tif}  (shape {norm_stack.shape})")
    return norm_stack, names, ref


# ============================================================================
# PART B, STEP 2 — CUT THE CITY STACK INTO TRAINING PATCHES
# ============================================================================
PATCH_SIZE = 64
STRIDE = 32


def extract_patches(stack, patch_size=PATCH_SIZE, stride=STRIDE, min_valid_frac=0.8):
    C, H, W = stack.shape
    patches = []
    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            patch = stack[:, y:y + patch_size, x:x + patch_size]
            if np.mean(np.isfinite(patch)) >= min_valid_frac:
                patches.append(np.nan_to_num(patch, nan=0.0))
    patches = (np.stack(patches, axis=0) if patches
               else np.zeros((0, C, patch_size, patch_size), dtype=np.float32))
    print(f"  extracted {patches.shape[0]} patches of size {patch_size}x{patch_size} ({C} channels)")
    return patches


# ============================================================================
# PART B, STEP 3 — CONVOLUTIONAL AUTOENCODER + VAE  ("City DNA" models)
# ============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 128


class PuneDataset(Dataset):
    def __init__(self, patches):
        self.patches = torch.from_numpy(patches).float()

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        return self.patches[idx]


def _conv_block(in_ch, out_ch, stride=2):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True),
    )


def _deconv_block(in_ch, out_ch, stride=2, output_padding=1):
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, output_padding=output_padding),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True),
    )


class ConvAutoencoder(nn.Module):
    def __init__(self, in_channels, latent_dim=LATENT_DIM, patch_size=PATCH_SIZE):
        super().__init__()
        feat_hw = patch_size // 16
        self.feat_hw = feat_hw

        self.encoder = nn.Sequential(
            _conv_block(in_channels, 32), _conv_block(32, 64),
            _conv_block(64, 128), _conv_block(128, 256),
        )
        self.flatten_dim = 256 * feat_hw * feat_hw
        self.to_latent = nn.Linear(self.flatten_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, self.flatten_dim)

        self.decoder = nn.Sequential(
            _deconv_block(256, 128), _deconv_block(128, 64), _deconv_block(64, 32),
            nn.ConvTranspose2d(32, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x).flatten(1)
        return self.to_latent(h)

    def decode(self, z):
        h = self.from_latent(z).view(-1, 256, self.feat_hw, self.feat_hw)
        return self.decoder(h)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


class ConvVAE(nn.Module):
    def __init__(self, in_channels, latent_dim=LATENT_DIM, patch_size=PATCH_SIZE):
        super().__init__()
        feat_hw = patch_size // 16
        self.feat_hw = feat_hw

        self.encoder = nn.Sequential(
            _conv_block(in_channels, 32), _conv_block(32, 64),
            _conv_block(64, 128), _conv_block(128, 256),
        )
        self.flatten_dim = 256 * feat_hw * feat_hw
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, self.flatten_dim)

        self.decoder = nn.Sequential(
            _deconv_block(256, 128), _deconv_block(128, 64), _deconv_block(64, 32),
            nn.ConvTranspose2d(32, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z):
        h = self.from_latent(z).view(-1, 256, self.feat_hw, self.feat_hw)
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta=0.5):
    recon_loss = F.mse_loss(recon, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl, recon_loss, kl


# ============================================================================
# PART B, STEP 4 — TRAINING LOOPS
# ============================================================================
def train_autoencoder(patches, epochs=30, batch_size=32, lr=1e-3, val_split=0.1):
    print(f"\n[TRAIN] Convolutional Autoencoder — {patches.shape[0]} patches, "
          f"{patches.shape[1]} channels, device={DEVICE}")
    dataset = PuneDataset(patches)
    n_val = max(1, int(len(dataset) * val_split))
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = ConvAutoencoder(in_channels=patches.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon, _ = model(batch)
            loss = F.mse_loss(recon, batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                recon, _ = model(batch)
                val_loss += F.mse_loss(recon, batch).item() * batch.size(0)
        val_loss /= len(val_ds)
        print(f"  epoch {epoch:3d}/{epochs}  train_mse={train_loss:.5f}  val_mse={val_loss:.5f}")

    torch.save(model.state_dict(), f"{OUT_DIR}/autoencoder_pune.pth")
    print(f"  saved -> {OUT_DIR}/autoencoder_pune.pth")
    return model


def train_vae(patches, epochs=30, batch_size=32, lr=1e-3, beta=0.5, val_split=0.1):
    print(f"\n[TRAIN] Variational Autoencoder — {patches.shape[0]} patches, "
          f"{patches.shape[1]} channels, device={DEVICE}")
    dataset = PuneDataset(patches)
    n_val = max(1, int(len(dataset) * val_split))
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = ConvVAE(in_channels=patches.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = train_recon = train_kl = 0.0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss, recon_l, kl_l = vae_loss(recon, batch, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch.size(0)
            train_recon += recon_l.item() * batch.size(0)
            train_kl += kl_l.item() * batch.size(0)
        n = len(train_ds)
        train_loss, train_recon, train_kl = train_loss / n, train_recon / n, train_kl / n

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                recon, mu, logvar = model(batch)
                loss, _, _ = vae_loss(recon, batch, mu, logvar, beta=beta)
                val_loss += loss.item() * batch.size(0)
        val_loss /= len(val_ds)
        print(f"  epoch {epoch:3d}/{epochs}  train_loss={train_loss:.5f} "
              f"(recon={train_recon:.5f} kl={train_kl:.5f})  val_loss={val_loss:.5f}")

    torch.save(model.state_dict(), f"{OUT_DIR}/vae_pune.pth")
    print(f"  saved -> {OUT_DIR}/vae_pune.pth")
    return model


if __name__ == "__main__":
    print(f"AOI (Pune): {PUNE_BBOX}")
    fetch_hls_s30()
    fetch_worldcover()
    fetch_osm()
    fetch_dem()
    fetch_worldpop()
    print("\nAll 5 datasets fetched into ./pune_datasets/")

    stack, channel_names, ref = build_city_stack()
    patches = extract_patches(stack)

    if patches.shape[0] < 8:
        print("\n[WARN] Very few patches extracted.")
    else:
        ae_model = train_autoencoder(patches, epochs=30)
        vae_model = train_vae(patches, epochs=30)
        print("\nDone. Models trained and saved into ./pune_datasets/")
