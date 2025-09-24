import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import cv2
from pytorch_msssim import ssim, ms_ssim
import lpips


def calculate_psnr(img1, img2, data_range=1.0):
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR).
    
    Args:
        img1: First image tensor (B, C, H, W) or numpy array
        img2: Second image tensor (B, C, H, W) or numpy array
        data_range: The data range of the input image (default: 1.0)
    
    Returns:
        PSNR value in dB
    """
    # Convert to numpy if tensor
    if torch.is_tensor(img1):
        img1 = img1.detach().cpu().numpy()
    if torch.is_tensor(img2):
        img2 = img2.detach().cpu().numpy()
    
    # Ensure same shape
    assert img1.shape == img2.shape, f"Image shapes don't match: {img1.shape} vs {img2.shape}"
    
    # Calculate MSE
    mse = np.mean((img1 - img2) ** 2)
    
    if mse == 0:
        return float('inf')
    
    # Calculate PSNR
    psnr = 20 * np.log10(data_range / np.sqrt(mse))
    return psnr


def calculate_ssim(img1, img2, data_range=1.0, win_size=11):
    """
    Calculate Structural Similarity Index (SSIM).
    
    Args:
        img1: First image tensor (B, C, H, W) or numpy array
        img2: Second image tensor (B, C, H, W) or numpy array
        data_range: The data range of the input image
        win_size: The side-length of the sliding window used in comparison
    
    Returns:
        SSIM value
    """
    # Convert to numpy if tensor
    if torch.is_tensor(img1):
        img1 = img1.detach().cpu().numpy()
    if torch.is_tensor(img2):
        img2 = img2.detach().cpu().numpy()
    
    # Ensure same shape
    assert img1.shape == img2.shape, f"Image shapes don't match: {img1.shape} vs {img2.shape}"
    
    # Handle different input shapes
    if len(img1.shape) == 4:
        # Batch of images
        ssim_values = []
        for i in range(img1.shape[0]):
            img1_single = np.squeeze(img1[i])
            img2_single = np.squeeze(img2[i])
            
            # Ensure 2D
            if len(img1_single.shape) == 3 and img1_single.shape[0] == 1:
                img1_single = img1_single[0]
                img2_single = img2_single[0]
            
            ssim_val = structural_similarity(
                img1_single, img2_single,
                data_range=data_range,
                win_size=win_size
            )
            ssim_values.append(ssim_val)
        
        return np.mean(ssim_values)
    
    elif len(img1.shape) == 3:
        # Single image with channel dimension
        img1 = np.squeeze(img1)
        img2 = np.squeeze(img2)
        
        return structural_similarity(
            img1, img2,
            data_range=data_range,
            win_size=win_size
        )
    
    else:
        # 2D image
        return structural_similarity(
            img1, img2,
            data_range=data_range,
            win_size=win_size
        )


def calculate_pytorch_ssim(img1, img2, data_range=1.0):
    """
    Calculate SSIM using PyTorch implementation.
    
    Args:
        img1: First image tensor (B, C, H, W)
        img2: Second image tensor (B, C, H, W)
        data_range: The data range of the input image
    
    Returns:
        SSIM value
    """
    # Ensure tensors are on the same device
    if img1.device != img2.device:
        img2 = img2.to(img1.device)
    
    ssim_val = ssim(img1, img2, data_range=data_range, size_average=True)
    return ssim_val.item()


def calculate_ms_ssim(img1, img2, data_range=1.0):
    """
    Calculate Multi-Scale SSIM.
    
    Args:
        img1: First image tensor (B, C, H, W)
        img2: Second image tensor (B, C, H, W)
        data_range: The data range of the input image
    
    Returns:
        MS-SSIM value
    """
    # Ensure tensors are on the same device
    if img1.device != img2.device:
        img2 = img2.to(img1.device)
    
    ms_ssim_val = ms_ssim(img1, img2, data_range=data_range, size_average=True)
    return ms_ssim_val.item()


def calculate_lpips(img1, img2, net='alex', device='cuda'):
    """
    Calculate LPIPS (Learned Perceptual Image Patch Similarity).
    
    Args:
        img1: First image tensor (B, C, H, W)
        img2: Second image tensor (B, C, H, W)
        net: Network to use ('alex', 'vgg', 'squeeze')
        device: Device to run on
    
    Returns:
        LPIPS value
    """
    # Initialize LPIPS
    lpips_model = lpips.LPIPS(net=net).to(device)
    
    # Ensure tensors are on the correct device
    img1 = img1.to(device)
    img2 = img2.to(device)
    
    # Convert grayscale to RGB if needed
    if img1.size(1) == 1:
        img1 = img1.repeat(1, 3, 1, 1)
    if img2.size(1) == 1:
        img2 = img2.repeat(1, 3, 1, 1)
    
    # LPIPS expects values in [-1, 1]
    img1 = img1 * 2 - 1
    img2 = img2 * 2 - 1
    
    with torch.no_grad():
        lpips_val = lpips_model(img1, img2)
    
    return lpips_val.mean().item()


def calculate_mse(img1, img2):
    """
    Calculate Mean Squared Error.
    
    Args:
        img1: First image
        img2: Second image
    
    Returns:
        MSE value
    """
    # Convert to numpy if tensor
    if torch.is_tensor(img1):
        img1 = img1.detach().cpu().numpy()
    if torch.is_tensor(img2):
        img2 = img2.detach().cpu().numpy()
    
    return np.mean((img1 - img2) ** 2)


def calculate_mae(img1, img2):
    """
    Calculate Mean Absolute Error.
    
    Args:
        img1: First image
        img2: Second image
    
    Returns:
        MAE value
    """
    # Convert to numpy if tensor
    if torch.is_tensor(img1):
        img1 = img1.detach().cpu().numpy()
    if torch.is_tensor(img2):
        img2 = img2.detach().cpu().numpy()
    
    return np.mean(np.abs(img1 - img2))


def calculate_thermal_metrics(pred, target, device='cuda'):
    """
    Calculate comprehensive metrics for thermal image evaluation.
    
    Args:
        pred: Predicted image tensor (B, C, H, W)
        target: Target image tensor (B, C, H, W)
        device: Device to run calculations on
    
    Returns:
        Dictionary of metric values
    """
    metrics = {}
    
    # Ensure tensors are on the same device
    pred = pred.to(device)
    target = target.to(device)
    
    # PSNR
    metrics['PSNR'] = calculate_psnr(pred, target)
    
    # SSIM (PyTorch implementation)
    metrics['SSIM'] = calculate_pytorch_ssim(pred, target)
    
    # MS-SSIM
    try:
        metrics['MS-SSIM'] = calculate_ms_ssim(pred, target)
    except:
        metrics['MS-SSIM'] = 0.0
    
    # LPIPS
    try:
        metrics['LPIPS'] = calculate_lpips(pred, target, device=device)
    except:
        metrics['LPIPS'] = 0.0
    
    # MSE
    metrics['MSE'] = calculate_mse(pred, target)
    
    # MAE
    metrics['MAE'] = calculate_mae(pred, target)
    
    # Thermal-specific metrics
    metrics.update(calculate_thermal_specific_metrics(pred, target))
    
    return metrics


def calculate_thermal_specific_metrics(pred, target):
    """
    Calculate thermal-specific metrics.
    
    Args:
        pred: Predicted thermal image
        target: Target thermal image
    
    Returns:
        Dictionary of thermal-specific metrics
    """
    # Convert to numpy
    if torch.is_tensor(pred):
        pred_np = pred.detach().cpu().numpy()
    else:
        pred_np = pred
    
    if torch.is_tensor(target):
        target_np = target.detach().cpu().numpy()
    else:
        target_np = target
    
    metrics = {}
    
    # Temperature difference preservation
    pred_flat = pred_np.flatten()
    target_flat = target_np.flatten()
    
    # Correlation coefficient
    corr_coef = np.corrcoef(pred_flat, target_flat)[0, 1]
    metrics['Correlation'] = corr_coef if not np.isnan(corr_coef) else 0.0
    
    # Temperature range preservation
    pred_range = pred_flat.max() - pred_flat.min()
    target_range = target_flat.max() - target_flat.min()
    range_preservation = min(pred_range, target_range) / max(pred_range, target_range)
    metrics['Range_Preservation'] = range_preservation
    
    # Gradient similarity (thermal edge preservation)
    pred_grad = np.gradient(np.squeeze(pred_np))
    target_grad = np.gradient(np.squeeze(target_np))
    
    pred_grad_mag = np.sqrt(pred_grad[0]**2 + pred_grad[1]**2)
    target_grad_mag = np.sqrt(target_grad[0]**2 + target_grad[1]**2)
    
    grad_corr = np.corrcoef(pred_grad_mag.flatten(), target_grad_mag.flatten())[0, 1]
    metrics['Gradient_Correlation'] = grad_corr if not np.isnan(grad_corr) else 0.0
    
    return metrics


class MetricsCalculator:
    """Class for calculating and tracking metrics."""
    
    def __init__(self, device='cuda'):
        self.device = device
        self.reset()
    
    def reset(self):
        """Reset accumulated metrics."""
        self.metrics = {
            'PSNR': [],
            'SSIM': [],
            'MS-SSIM': [],
            'LPIPS': [],
            'MSE': [],
            'MAE': [],
            'Correlation': [],
            'Range_Preservation': [],
            'Gradient_Correlation': []
        }
        self.count = 0
    
    def update(self, pred, target):
        """Update metrics with new predictions and targets."""
        batch_metrics = calculate_thermal_metrics(pred, target, self.device)
        
        for key, value in batch_metrics.items():
            if key in self.metrics:
                self.metrics[key].append(value)
        
        self.count += pred.size(0)
    
    def compute(self):
        """Compute average metrics."""
        avg_metrics = {}
        for key, values in self.metrics.items():
            if values:
                avg_metrics[key] = np.mean(values)
            else:
                avg_metrics[key] = 0.0
        
        return avg_metrics
    
    def get_summary(self):
        """Get a formatted summary of metrics."""
        avg_metrics = self.compute()
        
        summary = "Evaluation Metrics:\n"
        summary += "=" * 40 + "\n"
        summary += f"PSNR:                {avg_metrics['PSNR']:.2f} dB\n"
        summary += f"SSIM:                {avg_metrics['SSIM']:.4f}\n"
        summary += f"MS-SSIM:             {avg_metrics['MS-SSIM']:.4f}\n"
        summary += f"LPIPS:               {avg_metrics['LPIPS']:.4f}\n"
        summary += f"MSE:                 {avg_metrics['MSE']:.6f}\n"
        summary += f"MAE:                 {avg_metrics['MAE']:.6f}\n"
        summary += f"Correlation:         {avg_metrics['Correlation']:.4f}\n"
        summary += f"Range Preservation:  {avg_metrics['Range_Preservation']:.4f}\n"
        summary += f"Gradient Correlation: {avg_metrics['Gradient_Correlation']:.4f}\n"
        summary += "=" * 40
        
        return summary


if __name__ == "__main__":
    # Test metrics calculation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy data
    pred = torch.randn(2, 1, 128, 128).to(device)
    target = torch.randn(2, 1, 128, 128).to(device)
    
    # Calculate metrics
    metrics = calculate_thermal_metrics(pred, target, device)
    
    print("Test Metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    
    # Test metrics calculator
    calculator = MetricsCalculator(device)
    calculator.update(pred, target)
    summary = calculator.get_summary()
    print("\n" + summary)