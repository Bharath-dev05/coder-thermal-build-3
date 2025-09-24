import os
import argparse
import time
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from typing import cast, Sized

from models.esrgan import create_esrgan_model
from models.losses import create_loss_functions
from utils.data_utils import create_dataloaders
from utils.metrics import calculate_psnr, calculate_ssim
from utils.visualize import save_comparison_images
from configs.config_utils import load_config


class ESRGANTrainer:
    """ESRGAN trainer class."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create output directories
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'samples'), exist_ok=True)
        
        # Create models
        self.generator, self.discriminator = create_esrgan_model(
            scale=args.scale,
            num_feat=args.num_feat,
            num_block=args.num_block
        )
        
        self.generator.to(self.device)
        self.discriminator.to(self.device)
        
        # Create loss functions
        loss_config = {
            'pixel_weight': args.pixel_weight,
            'perceptual_weight': args.perceptual_weight,
            'ssim_weight': args.ssim_weight,
            'lpips_weight': args.lpips_weight,
            'adversarial_weight': args.adversarial_weight,
            'gan_type': args.gan_type
        }
        self.generator_loss, self.discriminator_loss = create_loss_functions(loss_config)
        self.generator_loss.to(self.device)
        self.discriminator_loss.to(self.device)
        
        # Create optimizers
        self.optimizer_g = optim.Adam(
            self.generator.parameters(),
            lr=args.lr_g,
            betas=(args.beta1, args.beta2)
        )
        
        self.optimizer_d = optim.Adam(
            self.discriminator.parameters(),
            lr=args.lr_d,
            betas=(args.beta1, args.beta2)
        )
        
        # Learning rate schedulers
        self.scheduler_g = optim.lr_scheduler.MultiStepLR(
            self.optimizer_g,
            milestones=args.lr_milestones,
            gamma=args.lr_gamma
        )
        
        self.scheduler_d = optim.lr_scheduler.MultiStepLR(
            self.optimizer_d,
            milestones=args.lr_milestones,
            gamma=args.lr_gamma
        )
        
        # Create data loaders using standardized dataset structure
        self.train_loader, self.val_loader, self.test_loader = create_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            scale_factor=args.scale,
            num_workers=args.num_workers
        )
        
        # Set dataset sizes for logging
        # Helper function to safely get dataset size
        def get_dataset_size(data_loader):
            if data_loader is None:
                return 0
            try:
                if hasattr(data_loader, 'dataset') and data_loader.dataset is not None:
                    # Type guard to ensure dataset has __len__ method
                    dataset = data_loader.dataset
                    len_method = getattr(dataset, '__len__', None)
                    if len_method is not None and callable(len_method):
                        return len(cast(Sized, dataset))
            except (AttributeError, TypeError, NotImplementedError):
                pass
            # Fallback: estimate from loader length and batch size
            batch_size = getattr(data_loader, 'batch_size', 1)
            return len(data_loader) * batch_size

        self.train_dataset_size = get_dataset_size(self.train_loader)
        self.val_dataset_size = get_dataset_size(self.val_loader)
        
        # Tensorboard writer
        self.writer = SummaryWriter(os.path.join(args.output_dir, 'logs'))
        
        # Training state
        self.start_epoch = 0
        self.best_psnr = 0.0
        
        # Resume from checkpoint if specified
        if args.resume:
            self.load_checkpoint(args.resume)
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.generator.train()
        self.discriminator.train()
        
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for i, (lr_imgs, hr_imgs) in enumerate(pbar):
            lr_imgs = lr_imgs.to(self.device)
            hr_imgs = hr_imgs.to(self.device)
            
            # -----------------
            # Train Discriminator
            # -----------------
            self.optimizer_d.zero_grad()
            
            # Generate fake images
            with torch.no_grad():
                fake_imgs = self.generator(lr_imgs)
            
            # Discriminator predictions
            d_real = self.discriminator(hr_imgs)
            d_fake = self.discriminator(fake_imgs.detach())
            
            # Discriminator loss
            d_losses = self.discriminator_loss(d_real, d_fake)
            d_loss = d_losses['total']
            
            d_loss.backward()
            self.optimizer_d.step()
            
            # -----------------
            # Train Generator
            # -----------------
            self.optimizer_g.zero_grad()
            
            # Generate fake images
            fake_imgs = self.generator(lr_imgs)
            
            # Generator loss
            g_losses = self.generator_loss(fake_imgs, hr_imgs, self.discriminator)
            g_loss = g_losses['total']
            
            g_loss.backward()
            self.optimizer_g.step()
            
            # Update running losses
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'G_loss': f'{g_loss.item():.4f}',
                'D_loss': f'{d_loss.item():.4f}'
            })
            
            # Log to tensorboard
            global_step = epoch * len(self.train_loader) + i
            
            if i % self.args.log_interval == 0:
                self.writer.add_scalar('Train/Generator_Loss', g_loss.item(), global_step)
                self.writer.add_scalar('Train/Discriminator_Loss', d_loss.item(), global_step)
                
                # Log individual generator losses
                for loss_name, loss_value in g_losses.items():
                    if loss_name != 'total':
                        self.writer.add_scalar(f'Train/G_{loss_name}', loss_value.item(), global_step)
                
                # Log individual discriminator losses
                for loss_name, loss_value in d_losses.items():
                    if loss_name != 'total':
                        self.writer.add_scalar(f'Train/D_{loss_name}', loss_value.item(), global_step)
        
        # Average losses for the epoch
        avg_g_loss = epoch_g_loss / len(self.train_loader)
        avg_d_loss = epoch_d_loss / len(self.train_loader)
        
        return avg_g_loss, avg_d_loss
    
    def validate(self, epoch):
        """Validate the model."""
        if self.val_loader is None:
            return 0.0, 0.0
        
        self.generator.eval()
        
        total_psnr = 0.0
        total_ssim = 0.0
        
        with torch.no_grad():
            for i, (lr_imgs, hr_imgs) in enumerate(self.val_loader):
                lr_imgs = lr_imgs.to(self.device)
                hr_imgs = hr_imgs.to(self.device)
                
                # Generate super-resolved images
                sr_imgs = self.generator(lr_imgs)
                
                # Calculate metrics
                for j in range(sr_imgs.size(0)):
                    psnr_val = calculate_psnr(sr_imgs[j:j+1], hr_imgs[j:j+1])
                    if isinstance(psnr_val, (tuple, list)):
                        psnr_val = psnr_val[0]
                    ssim_val = calculate_ssim(sr_imgs[j:j+1], hr_imgs[j:j+1])
                    if isinstance(ssim_val, (tuple, list)):
                        ssim_val = ssim_val[0]
                    
                    total_psnr += float(psnr_val)
                    total_ssim += float(ssim_val)
                
                # Save sample images
                if i == 0:
                    save_comparison_images(
                        lr_imgs[:4], hr_imgs[:4], sr_imgs[:4],
                        os.path.join(self.args.output_dir, 'samples', f'epoch_{epoch:03d}.png')
                    )
        
        # Calculate dataset length safely
        dataset_len = 0
        try:
            if hasattr(self.val_loader, 'dataset') and self.val_loader.dataset is not None:
                dataset = self.val_loader.dataset
                len_method = getattr(dataset, '__len__', None)
                if len_method is not None and callable(len_method):
                    dataset_len = len(cast(Sized, dataset))
                else:
                    # Fallback to estimate based on batch size and loader length
                    batch_size = getattr(self.val_loader, 'batch_size', 1)
                    dataset_len = len(self.val_loader) * batch_size
            else:
                # Fallback to estimate based on batch size and loader length
                batch_size = getattr(self.val_loader, 'batch_size', 1)
                dataset_len = len(self.val_loader) * batch_size
        except (AttributeError, TypeError, NotImplementedError):
            # Final fallback
            batch_size = getattr(self.val_loader, 'batch_size', 1)
            dataset_len = len(self.val_loader) * batch_size

        avg_psnr = total_psnr / dataset_len
        avg_ssim = total_ssim / dataset_len
        
        return avg_psnr, avg_ssim
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'generator': self.generator.state_dict(),
            'discriminator': self.discriminator.state_dict(),
            'optimizer_g': self.optimizer_g.state_dict(),
            'optimizer_d': self.optimizer_d.state_dict(),
            'scheduler_g': self.scheduler_g.state_dict(),
            'scheduler_d': self.scheduler_d.state_dict(),
            'best_psnr': self.best_psnr,
            'args': self.args
        }
        
        # Save latest checkpoint
        torch.save(checkpoint, os.path.join(self.args.output_dir, 'checkpoints', 'latest.pth'))
        
        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, os.path.join(self.args.output_dir, 'checkpoints', 'best.pth'))
        
        # Save periodic checkpoint
        if epoch % self.args.save_interval == 0:
            torch.save(checkpoint, os.path.join(self.args.output_dir, 'checkpoints', f'epoch_{epoch:03d}.pth'))
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.generator.load_state_dict(checkpoint['generator'])
        self.discriminator.load_state_dict(checkpoint['discriminator'])
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g'])
        self.optimizer_d.load_state_dict(checkpoint['optimizer_d'])
        self.scheduler_g.load_state_dict(checkpoint['scheduler_g'])
        self.scheduler_d.load_state_dict(checkpoint['scheduler_d'])
        
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_psnr = checkpoint['best_psnr']
        
        print(f"Resumed from epoch {self.start_epoch}, best PSNR: {self.best_psnr:.2f}")
    
    def train(self):
        """Main training loop."""
        print(f"Starting training from epoch {self.start_epoch}")
        print(f"Device: {self.device}")
        # Safely print dataset sizes
        train_dataset_size = 0
        try:
            if hasattr(self.train_loader, 'dataset') and self.train_loader.dataset is not None:
                dataset = self.train_loader.dataset
                len_method = getattr(dataset, '__len__', None)
                if len_method is not None and callable(len_method):
                    train_dataset_size = len(cast(Sized, dataset))
        except (AttributeError, TypeError, NotImplementedError):
            pass
        print(f"Training samples: {train_dataset_size}")
        
        if self.val_loader:
            val_dataset_size = 0
            try:
                if hasattr(self.val_loader, 'dataset') and self.val_loader.dataset is not None:
                    dataset = self.val_loader.dataset
                    len_method = getattr(dataset, '__len__', None)
                    if len_method is not None and callable(len_method):
                        val_dataset_size = len(cast(Sized, dataset))
            except (AttributeError, TypeError, NotImplementedError):
                pass
            print(f"Validation samples: {val_dataset_size}")
        
        for epoch in range(self.start_epoch, self.args.num_epochs):
            start_time = time.time()
            
            # Train for one epoch
            avg_g_loss, avg_d_loss = self.train_epoch(epoch)
            
            # Validate
            avg_psnr, avg_ssim = self.validate(epoch)
            
            # Update learning rates
            self.scheduler_g.step()
            self.scheduler_d.step()
            
            # Log epoch results
            epoch_time = time.time() - start_time
            
            print(f"\nEpoch {epoch:03d} ({epoch_time:.1f}s):")
            print(f"  Generator Loss: {avg_g_loss:.4f}")
            print(f"  Discriminator Loss: {avg_d_loss:.4f}")
            if self.val_loader:
                print(f"  PSNR: {avg_psnr:.2f} dB")
                print(f"  SSIM: {avg_ssim:.4f}")
            
            # Tensorboard logging
            self.writer.add_scalar('Epoch/Generator_Loss', avg_g_loss, epoch)
            self.writer.add_scalar('Epoch/Discriminator_Loss', avg_d_loss, epoch)
            self.writer.add_scalar('Epoch/Learning_Rate_G', self.scheduler_g.get_last_lr()[0], epoch)
            self.writer.add_scalar('Epoch/Learning_Rate_D', self.scheduler_d.get_last_lr()[0], epoch)
            
            if self.val_loader:
                self.writer.add_scalar('Validation/PSNR', avg_psnr, epoch)
                self.writer.add_scalar('Validation/SSIM', avg_ssim, epoch)
            
            # Save checkpoint
            is_best = avg_psnr > self.best_psnr
            if is_best:
                self.best_psnr = avg_psnr
            
            self.save_checkpoint(epoch, is_best)
        
        print("Training completed!")
        self.writer.close()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train ESRGAN for thermal image super-resolution')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Root directory of dataset with standard structure (containing train/val/test subdirectories)')
    
    # Model arguments
    parser.add_argument('--scale', type=int, default=4, choices=[2, 4, 8],
                        help='Super-resolution scale factor')
    parser.add_argument('--num_feat', type=int, default=64,
                        help='Number of features in the model')
    parser.add_argument('--num_block', type=int, default=23,
                        help='Number of RRDB blocks')
    
    # Training arguments
    parser.add_argument('--num_epochs', type=int, default=1000,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for training')
    parser.add_argument('--patch_size', type=int, default=128,
                        help='Patch size for training')
    parser.add_argument('--lr_g', type=float, default=1e-4,
                        help='Learning rate for generator')
    parser.add_argument('--lr_d', type=float, default=1e-4,
                        help='Learning rate for discriminator')
    parser.add_argument('--beta1', type=float, default=0.9,
                        help='Beta1 for Adam optimizer')
    parser.add_argument('--beta2', type=float, default=0.999,
                        help='Beta2 for Adam optimizer')
    
    # Loss weights
    parser.add_argument('--pixel_weight', type=float, default=1.0,
                        help='Weight for pixel loss')
    parser.add_argument('--perceptual_weight', type=float, default=1.0,
                        help='Weight for perceptual loss')
    parser.add_argument('--ssim_weight', type=float, default=0.5,
                        help='Weight for SSIM loss')
    parser.add_argument('--lpips_weight', type=float, default=0.1,
                        help='Weight for LPIPS loss')
    parser.add_argument('--adversarial_weight', type=float, default=0.005,
                        help='Weight for adversarial loss')
    parser.add_argument('--gan_type', type=str, default='vanilla', choices=['vanilla', 'lsgan', 'wgan'],
                        help='Type of GAN loss')
    
    # Learning rate schedule
    parser.add_argument('--lr_milestones', type=int, nargs='+', default=[500, 800],
                        help='Milestones for learning rate decay')
    parser.add_argument('--lr_gamma', type=float, default=0.5,
                        help='Gamma for learning rate decay')
    
    # Other arguments
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory for checkpoints and logs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume training from checkpoint')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers for data loading')
    parser.add_argument('--log_interval', type=int, default=10,
                        help='Logging interval')
    parser.add_argument('--save_interval', type=int, default=50,
                        help='Save interval for checkpoints')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    
    # Create trainer and start training
    trainer = ESRGANTrainer(args)
    trainer.train()