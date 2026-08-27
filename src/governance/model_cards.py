from typing import Dict, Any

MODEL_CARDS = {
    "autoencoder": {
        "model_name": "Convolutional Denoising Autoencoder (City DNA Compression)",
        "version": "1.0.0",
        "purpose": "Non-linear feature extraction, atmospheric noise suppression, and deterministic spatial compression of multi-spectral Earth observation imagery.",
        "input_specification": "4 × 64 × 64 tensor (B2 Blue, B3 Green, B4 Red, B8 NIR surface reflectance normalized to [0.0, 1.0]).",
        "output_specification": "Reconstructed patch [4, 64, 64] and deterministic latent spatial embedding [128, 8, 8] (8,192 elements).",
        "training_data": "NASA HLS HLSS30 v002 satellite imagery over Pune, India.",
        "training_procedure": "Trained with Adam optimizer (lr=1e-3, batch=32, MSE loss) with in-memory Gaussian noise injection (sigma=0.05).",
        "evaluation_metrics": "MSE, MAE, PSNR (dB), multi-channel SSIM, and Relative Reconstruction Error Reduction %.",
        "limitations": [
            "Trained specifically on 30m GSD multi-spectral satellite imagery.",
            "Cannot infer micro-scale architectural elements below 30m resolution.",
            "Reconstructions may smooth out fine high-frequency linear road boundaries."
        ],
        "known_failure_cases": "Heavy cloud shadow occlusion or missing spectral bands in input rasters.",
        "intended_use": "Satellite feature compression, spectral anomaly detection, and land-surface representation learning for urban research.",
        "prohibited_use": "Autonomous property boundary dispute resolution or military tactical surveillance."
    },
    "vae": {
        "model_name": "Convolutional Variational Autoencoder (City DNA Probabilistic Generator)",
        "version": "1.0.0",
        "purpose": "Learns a continuous, smooth probabilistic latent distribution N(mu, sigma) to enable sampling and spatial candidate generation.",
        "input_specification": "4 × 64 × 64 multi-spectral satellite tensor.",
        "output_specification": "Reconstructed patch [4, 64, 64], mean vector mu [256], log-variance vector logvar [256].",
        "training_data": "NASA HLS HLSS30 v002 multi-spectral patches (Pune study area).",
        "training_procedure": "Trained with Adam (lr=1e-3) optimizing MSE reconstruction loss + beta*KL divergence (beta=0.001).",
        "evaluation_metrics": "Reconstruction MSE, KL divergence, total loss.",
        "limitations": [
            "VAE latent space approximates real urban distributions; samples are exploratory candidates, NOT finalized municipal zoning plans.",
            "Posterior collapse risk if beta is uncalibrated."
        ],
        "known_failure_cases": "Extrapolating outside the training geographic terrain distribution.",
        "intended_use": "Generating 'VAE Generated Spatial Candidates' for urban planners to explore morphological alternatives.",
        "prohibited_use": "Direct autonomous municipal land allocation without certified urban planner review."
    },
    "latent_diffusion": {
        "model_name": "Latent Diffusion DDPM Spatial Synthesizer",
        "version": "1.0.0",
        "purpose": "Reverse diffusion process operating on 256-D VAE latent space for spatial representation synthesis.",
        "input_specification": "Gaussian noise vector z_T ~ N(0, I) in 256-D latent space.",
        "output_specification": "Denoised latent vector z_0 -> decoded by VAE into 4x64x64 multi-spectral candidate patch.",
        "training_data": "Latent embeddings extracted from NASA HLS Pune patches.",
        "training_procedure": "50-timestep DDPM with sinusoidal time embeddings and residual LayerNorm MLP blocks.",
        "evaluation_metrics": "Latent norm stability, empirical spectral consistency.",
        "limitations": [
            "Generates learned spatial candidate configurations, not engineered civil blueprints.",
            "Requires trained VAE decoder for spatial projection."
        ],
        "known_failure_cases": "High-variance latent sampling under non-deterministic seeds.",
        "intended_use": "Spatial candidate exploration under scenario constraints.",
        "prohibited_use": "Autonomous real-estate development or public expenditure commitment."
    }
}

def get_model_card(model_key: str) -> Dict[str, Any]:
    """Retrieves structured model card by key."""
    return MODEL_CARDS.get(model_key, {})
