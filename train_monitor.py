import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from typing import Optional

class TrainingMonitor:
    """Enhanced training monitor for thermal image super-resolution."""
    
    def __init__(self, output_dir: str, model_name: str = "ESRGAN"):
        """
        Initialize training monitor.
        
        Args:
            output_dir: Directory for saving monitoring results
            model_name: Name of the model for logging
        """
        self.output_dir = Path(output_dir)
        self.model_name = model_name
        
        # Create directories
        self.figures_dir = self.output_dir / "figures"
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.logs_dir = self.output_dir / "logs"
        
        for directory in [self.figures_dir, self.checkpoints_dir, self.logs_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize metrics storage
        self.metrics_history = {
            'epoch': [],
            'g_loss': [],
            'd_loss': [],
            'psnr': [],
            'ssim': [],
            'lr_g': [],
            'lr_d': []
        }
        
        # Create logger
        self.log_file = self.logs_dir / f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self._log(f"=== {model_name} Training Monitor Initialized ===")
        self._log(f"Output directory: {output_dir}")
        
    def _log(self, message: str):
        """Log message to file and console."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_message = f"[{timestamp}] {message}"
        
        print(log_message)
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(log_message + '\n')
    
    def update_metrics(self, epoch: int, g_loss: float, d_loss: float, 
                      psnr: Optional[float] = None, ssim: Optional[float] = None, 
                      lr_g: Optional[float] = None, lr_d: Optional[float] = None):
        """
        Update metrics history.
        
        Args:
            epoch: Current epoch
            g_loss: Generator loss
            d_loss: Discriminator loss
            psnr: PSNR value (optional)
            ssim: SSIM value (optional)
            lr_g: Generator learning rate (optional)
            lr_d: Discriminator learning rate (optional)
        """
        self.metrics_history['epoch'].append(epoch)
        self.metrics_history['g_loss'].append(g_loss)
        self.metrics_history['d_loss'].append(d_loss)
        
        if psnr is not None:
            self.metrics_history['psnr'].append(psnr)
        if ssim is not None:
            self.metrics_history['ssim'].append(ssim)
        if lr_g is not None:
            self.metrics_history['lr_g'].append(lr_g)
        if lr_d is not None:
            self.metrics_history['lr_d'].append(lr_d)
        
        # Log metrics
        log_msg = f"Epoch {epoch:03d}: G_loss={g_loss:.4f}, D_loss={d_loss:.4f}"
        if psnr is not None:
            log_msg += f", PSNR={psnr:.2f}dB"
        if ssim is not None:
            log_msg += f", SSIM={ssim:.4f}"
        if lr_g is not None:
            log_msg += f", LR_G={lr_g:.2e}"
        
        self._log(log_msg)
    
    def save_sample_images(self, lr_img: torch.Tensor, hr_img: torch.Tensor, 
                          sr_img: torch.Tensor, epoch: int, sample_idx: int = 0):
        """
        Save sample comparison images.
        
        Args:
            lr_img: Low-resolution image tensor
            hr_img: High-resolution image tensor
            sr_img: Super-resolved image tensor
            epoch: Current epoch
            sample_idx: Sample index
        """
        try:
            # Convert tensors to numpy
            lr_np = lr_img[sample_idx].cpu().numpy().squeeze()
            hr_np = hr_img[sample_idx].cpu().numpy().squeeze()
            sr_np = sr_img[sample_idx].cpu().numpy().squeeze()
            
            # Create comparison figure
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            im0 = axes[0].imshow(lr_np, cmap='gray')
            axes[0].set_title('Low-Resolution')
            axes[0].axis('off')
            plt.colorbar(im0, ax=axes[0])
            
            im1 = axes[1].imshow(hr_np, cmap='gray')
            axes[1].set_title('High-Resolution (Ground Truth)')
            axes[1].axis('off')
            plt.colorbar(im1, ax=axes[1])
            
            im2 = axes[2].imshow(sr_np, cmap='gray')
            axes[2].set_title('Super-Resolved')
            axes[2].axis('off')
            plt.colorbar(im2, ax=axes[2])
            
            plt.suptitle(f'{self.model_name} - Epoch {epoch:03d}', fontsize=16)
            plt.tight_layout()
            
            # Save figure
            fig_path = self.figures_dir / f"comparison_epoch_{epoch:03d}_sample_{sample_idx}.png"
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            self._log(f"Saved sample comparison: {fig_path}")
            
        except Exception as e:
            self._log(f"Error saving sample images: {str(e)}")
    
    def plot_training_curves(self):
        """Plot training curves."""
        try:
            if len(self.metrics_history['epoch']) == 0:
                return
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # Generator and Discriminator Loss
            axes[0, 0].plot(self.metrics_history['epoch'], self.metrics_history['g_loss'], 
                          label='Generator', color='blue')
            axes[0, 0].plot(self.metrics_history['epoch'], self.metrics_history['d_loss'], 
                          label='Discriminator', color='red')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].set_title('Generator and Discriminator Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # PSNR
            if len(self.metrics_history['psnr']) > 0:
                axes[0, 1].plot(self.metrics_history['epoch'][:len(self.metrics_history['psnr'])], 
                              self.metrics_history['psnr'], color='green')
                axes[0, 1].set_xlabel('Epoch')
                axes[0, 1].set_ylabel('PSNR (dB)')
                axes[0, 1].set_title('PSNR')
                axes[0, 1].grid(True, alpha=0.3)
            else:
                axes[0, 1].text(0.5, 0.5, 'No PSNR data', ha='center', va='center', 
                             transform=axes[0, 1].transAxes, fontsize=12)
                axes[0, 1].set_title('PSNR')
                axes[0, 1].axis('off')
            
            # SSIM
            if len(self.metrics_history['ssim']) > 0:
                axes[1, 0].plot(self.metrics_history['epoch'][:len(self.metrics_history['ssim'])], 
                              self.metrics_history['ssim'], color='purple')
                axes[1, 0].set_xlabel('Epoch')
                axes[1, 0].set_ylabel('SSIM')
                axes[1, 0].set_title('SSIM')
                axes[1, 0].grid(True, alpha=0.3)
            else:
                axes[1, 0].text(0.5, 0.5, 'No SSIM data', ha='center', va='center', 
                             transform=axes[1, 0].transAxes, fontsize=12)
                axes[1, 0].set_title('SSIM')
                axes[1, 0].axis('off')
            
            # Learning Rates
            if len(self.metrics_history['lr_g']) > 0:
                axes[1, 1].plot(self.metrics_history['epoch'][:len(self.metrics_history['lr_g'])], 
                              self.metrics_history['lr_g'], label='Generator', color='orange')
                if len(self.metrics_history['lr_d']) > 0:
                    axes[1, 1].plot(self.metrics_history['epoch'][:len(self.metrics_history['lr_d'])], 
                                  self.metrics_history['lr_d'], label='Discriminator', color='brown')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Learning Rate')
                axes[1, 1].set_title('Learning Rates')
                axes[1, 1].legend()
                axes[1, 1].set_yscale('log')
                axes[1, 1].grid(True, alpha=0.3)
            else:
                axes[1, 1].text(0.5, 0.5, 'No LR data', ha='center', va='center', 
                             transform=axes[1, 1].transAxes, fontsize=12)
                axes[1, 1].set_title('Learning Rates')
                axes[1, 1].axis('off')
            
            plt.suptitle(f'{self.model_name} Training Curves', fontsize=16)
            plt.tight_layout()
            
            # Save figure
            fig_path = self.figures_dir / "training_curves.png"
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            self._log(f"Saved training curves: {fig_path}")
            
        except Exception as e:
            self._log(f"Error plotting training curves: {str(e)}")
    
    def save_checkpoint(self, model, optimizer_g, optimizer_d, epoch: int, 
                       is_best: bool = False):
        """
        Save model checkpoint.
        
        Args:
            model: Model to save
            optimizer_g: Generator optimizer
            optimizer_d: Discriminator optimizer
            epoch: Current epoch
            is_best: Whether this is the best model
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_g_state_dict': optimizer_g.state_dict(),
            'optimizer_d_state_dict': optimizer_d.state_dict(),
            'metrics_history': self.metrics_history
        }
        
        # Save latest checkpoint
        latest_path = self.checkpoints_dir / 'latest.pth'
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoints_dir / 'best.pth'
            torch.save(checkpoint, best_path)
            self._log(f"Saved best model checkpoint: {best_path}")
        
        # Save periodic checkpoint
        if epoch % 50 == 0:  # Save every 50 epochs
            periodic_path = self.checkpoints_dir / f'epoch_{epoch:03d}.pth'
            torch.save(checkpoint, periodic_path)
            self._log(f"Saved periodic checkpoint: {periodic_path}")
        
        self._log(f"Saved checkpoint at epoch {epoch}")
    
    def close(self):
        """Close the monitor and save final plots."""
        self.plot_training_curves()
        self._log("Training monitor closed")