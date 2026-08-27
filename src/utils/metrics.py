import numpy as np
import torch
import math
from typing import Dict, Union, Tuple

try:
    from skimage.metrics import structural_similarity as ssim_fn
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

def calculate_mse(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray]
) -> float:
    """Calculates Mean Squared Error between prediction and target."""
    if isinstance(pred, torch.Tensor):
        pred_np = pred.detach().cpu().numpy()
    else:
        pred_np = np.asarray(pred)

    if isinstance(target, torch.Tensor):
        target_np = target.detach().cpu().numpy()
    else:
        target_np = np.asarray(target)

    return float(np.mean((pred_np - target_np) ** 2))

def calculate_mae(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray]
) -> float:
    """Calculates Mean Absolute Error between prediction and target."""
    if isinstance(pred, torch.Tensor):
        pred_np = pred.detach().cpu().numpy()
    else:
        pred_np = np.asarray(pred)

    if isinstance(target, torch.Tensor):
        target_np = target.detach().cpu().numpy()
    else:
        target_np = np.asarray(target)

    return float(np.mean(np.abs(pred_np - target_np)))

def calculate_psnr(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    max_val: float = 1.0
) -> float:
    """
    Calculates Peak Signal-to-Noise Ratio (PSNR) in dB.
    Data is assumed to be normalized to [0, max_val].
    """
    mse = calculate_mse(pred, target)
    if mse <= 1e-12:
        return 100.0  # Numerical threshold for identical images
    return float(20.0 * math.log10(max_val) - 10.0 * math.log10(mse))

def _pure_numpy_ssim(x: np.ndarray, y: np.ndarray, data_range: float = 1.0) -> float:
    """
    Computes SSIM for 2D arrays using standard Wang et al. formula.
    """
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_x = float(np.mean(x))
    mu_y = float(np.mean(y))
    sigma_x_sq = float(np.var(x))
    sigma_y_sq = float(np.var(y))
    sigma_xy = float(np.mean((x - mu_x) * (y - mu_y)))

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x_sq + sigma_y_sq + c2)

    if denominator == 0:
        return 1.0
    return float(numerator / denominator)

def calculate_ssim(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    data_range: float = 1.0
) -> float:
    """
    Calculates Multi-Channel Structural Similarity Index (SSIM).
    Supports shapes [C, H, W], [B, C, H, W], or [H, W, C].
    """
    if isinstance(pred, torch.Tensor):
        pred_np = pred.detach().cpu().numpy()
    else:
        pred_np = np.asarray(pred, dtype=np.float32)

    if isinstance(target, torch.Tensor):
        target_np = target.detach().cpu().numpy()
    else:
        target_np = np.asarray(target, dtype=np.float32)

    if pred_np.ndim == 4:
        scores = []
        for b in range(pred_np.shape[0]):
            scores.append(_single_ssim(pred_np[b], target_np[b], data_range))
        return float(np.mean(scores))
    elif pred_np.ndim == 3:
        return float(_single_ssim(pred_np, target_np, data_range))
    elif pred_np.ndim == 2:
        return float(_single_ssim(pred_np, target_np, data_range))
    else:
        raise ValueError(f"Unsupported array shape for SSIM calculation: {pred_np.shape}")

def _single_ssim(p: np.ndarray, t: np.ndarray, data_range: float) -> float:
    if p.ndim == 2:
        if HAS_SKIMAGE:
            return float(ssim_fn(p, t, data_range=data_range, gaussian_weights=True, use_sample_covariance=False))
        return _pure_numpy_ssim(p, t, data_range)

    # Channels first: [C, H, W]
    if p.shape[0] in [1, 3, 4] and p.shape[0] < p.shape[1]:
        channel_ssims = []
        for c in range(p.shape[0]):
            ch_p = p[c]
            ch_t = t[c]
            if HAS_SKIMAGE:
                score = ssim_fn(ch_p, ch_t, data_range=data_range, gaussian_weights=True, use_sample_covariance=False)
            else:
                score = _pure_numpy_ssim(ch_p, ch_t, data_range)
            channel_ssims.append(score)
        return float(np.mean(channel_ssims))
    else:
        if HAS_SKIMAGE:
            return float(ssim_fn(p, t, data_range=data_range, channel_axis=2 if p.ndim == 3 else None, gaussian_weights=True, use_sample_covariance=False))
        # fallback channel-wise
        if p.ndim == 3:
            channel_ssims = [_pure_numpy_ssim(p[:, :, c], t[:, :, c], data_range) for c in range(p.shape[2])]
            return float(np.mean(channel_ssims))
        return _pure_numpy_ssim(p, t, data_range)

def calculate_relative_reconstruction_error_reduction(
    noisy_mse: float,
    recon_mse: float
) -> float:
    """
    Calculates Relative Reconstruction Error Reduction:
    = 1.0 - (recon_MSE / noisy_MSE)
    Measures the proportional noise variance removed by the autoencoder.
    """
    if noisy_mse <= 1e-12:
        return 0.0
    reduction = 1.0 - (recon_mse / noisy_mse)
    return float(reduction)

def calculate_difference_map(
    orig: Union[torch.Tensor, np.ndarray],
    recon: Union[torch.Tensor, np.ndarray]
) -> np.ndarray:
    """Computes absolute error difference map: abs(original - reconstructed)."""
    if isinstance(orig, torch.Tensor):
        orig_np = orig.detach().cpu().numpy()
    else:
        orig_np = np.asarray(orig)

    if isinstance(recon, torch.Tensor):
        recon_np = recon.detach().cpu().numpy()
    else:
        recon_np = np.asarray(recon)

    return np.abs(orig_np - recon_np)

def calculate_all_metrics(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    noisy: Optional[Union[torch.Tensor, np.ndarray]] = None,
    data_range: float = 1.0
) -> Dict[str, float]:
    """Calculates all evaluation metrics: MSE, MAE, PSNR, SSIM, and relative reduction if noisy is passed."""
    recon_mse = calculate_mse(pred, target)
    res = {
        "mse": recon_mse,
        "mae": calculate_mae(pred, target),
        "psnr": calculate_psnr(pred, target, max_val=data_range),
        "ssim": calculate_ssim(pred, target, data_range=data_range),
    }
    if noisy is not None:
        noisy_mse = calculate_mse(noisy, target)
        res["noisy_mse"] = noisy_mse
        res["relative_error_reduction"] = calculate_relative_reconstruction_error_reduction(noisy_mse, recon_mse)
    return res
