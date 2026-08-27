# UrbanGen AI — AI-Powered Sustainable Smart City Planning

UrbanGen AI is an Earth Observation and AI-driven spatial representation platform utilizing **NASA HLS (HLSS30 v002)** satellite imagery. It employs deep Convolutional Denoising Autoencoders for feature extraction and Convolutional Variational Autoencoders (VAE) for probabilistic spatial candidate generation, integrated with a professional Streamlit GIS dashboard.

---

## 🛰️ Key Features

- **Real NASA HLS Satellite Data Pipeline**: Native support for Sentinel-2 / Landsat HLS 4-band rasters: B2 (Blue), B3 (Green), B4 (Red), B8 (Near Infrared) with True Color RGB (B4/B3/B2) rendering.
- **Convolutional Denoising Autoencoder**: 3-stage downsampling ($64\times 64 \to 8\times 8$, $128 \times 8 \times 8$ latent) with in-memory Gaussian noise injection ($\sigma = 0.05$).
- **Convolutional Variational Autoencoder (VAE)**: 256-D latent space $\mathcal{N}(\mu, \Sigma)$, reparameterization trick, MSE reconstruction $+ \beta \cdot \text{KL}$ loss ($\beta = 0.001$).
- **Probabilistic Candidate Generation**: Generates *VAE Generated Spatial Candidates* with spectral statistics and latent norm analysis.
- **Latent Space PCA Analytics**: 2D Principal Component Analysis projections with city/scene filtering.
- **Enterprise Streamlit GIS GUI**: Multi-page dashboard with operational metrics, spectral explorer, live reconstruction, and loss curves.

---

## 📁 Project Structure

```
UrbanGen-AI/
├── app.py                      # Professional Streamlit GIS Application
├── configs/
│   ├── cities.yaml             # City geographic & UTM metadata
│   ├── datasets.yaml           # NASA HLS band & scaling specs
│   └── model.yaml              # Hyperparameters & architectures
├── data/
│   ├── raw/hls/                # NASA HLS scenes (.tif / .npz)
│   ├── processed/
│   ├── patches/                # 4x64x64 satellite patches
│   │   ├── train/
│   │   ├── validation/
│   │   └── test/
│   └── manifests/
├── models/
│   ├── autoencoder/            # Conv Autoencoder (model, dataset, train, eval, infer)
│   └── vae/                    # Conv VAE (model, dataset, train, eval, generate)
├── experiments/
│   ├── autoencoder/            # Checkpoints, results, loss logs
│   └── vae/                    # Checkpoints, results, loss logs
├── src/
│   ├── data/                   # HLS raster loader & patch extractor
│   ├── preprocessing/          # Reflectance normalization & noise
│   ├── visualization/          # Multi-spectral & PCA plots
│   └── utils/                  # Metrics (MSE, MAE, PSNR, SSIM) & config
├── scripts/
│   ├── train_autoencoder.py    # CLI Autoencoder training
│   ├── evaluate_autoencoder.py # CLI Autoencoder evaluation
│   ├── train_vae.py            # CLI VAE training
│   └── generate_vae.py         # CLI VAE spatial candidate generator
└── tests/                      # Automated Pytest suite
```

---

## ⚡ Quickstart

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Run Automated Tests
```bash
python -m pytest
```

### 3. Training & Evaluation
```bash
# Train Autoencoder
python scripts/train_autoencoder.py --epochs 50 --batch-size 32

# Evaluate Autoencoder
python scripts/evaluate_autoencoder.py

# Train VAE
python scripts/train_vae.py --epochs 50 --batch-size 32 --beta 0.001

# Generate VAE Spatial Candidates
python scripts/generate_vae.py --candidates 5 --seed 42
```

### 4. Launch Streamlit GUI
```bash
streamlit run app.py
```

---

## 🛡️ Real Data Integrity Policy

UrbanGen AI strictly enforces real data integrity:
- **No synthetic/fake data generation** is used for training or simulation.
- If real NASA HLS data or model checkpoints are not present, the system clearly notifies: `"REAL HLS DATA REQUIRED"` / `"Autoencoder checkpoint not found. Train the model first."` without crashing.
