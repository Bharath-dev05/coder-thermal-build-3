import os
import torch
import argparse
from pathlib import Path
import numpy as np

# Import our components
from configs.config_utils import load_config, Config
from data.prepare_dataset import prepare_dataset
from models.esrgan import create_esrgan_model
from models.losses import create_loss_functions
from utils.data_utils import create_dataloaders
from train_monitor import TrainingMonitor
from utils.metrics import calculate_psnr, calculate_ssim


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train ESRGAN for thermal image super-resolution')
    
    # Required arguments
    parser.add_argument('--config', type=str, required=True,
                        help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Root directory of dataset')
    
    # Optional arguments
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--prepare_data', action='store_true',
                        help='Prepare dataset before training')
    parser.add_argument('--input_dir', type=str, default=None,
                        help='Input directory for dataset preparation (required if --prepare_data)')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load configuration
    config: Config = load_config(args.config)
    
    # Update config with command line arguments
    config.data.data_dir = args.data_dir
    
    # Prepare dataset if requested
    if args.prepare_data:
        if not args.input_dir:
            raise ValueError("--input_dir is required when using --prepare_data")
        
        print("Preparing dataset...")
        prepare_dataset(
            input_dir=args.input_dir,
            output_dir=args.data_dir,
            scale_factor=config.data.scale,
            target_size=(config.data.patch_size, config.data.patch_size),
            validation_split=0.1,
            test_split=0.1
        )
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(config.output.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize training monitor
    monitor = TrainingMonitor(
        output_dir=str(output_dir),
        model_name="Thermal-ESRGAN"
    )
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=config.data.batch_size,
        patch_size=config.data.patch_size,
        scale_factor=config.data.scale,
        num_workers=config.data.num_workers
    )
    
    # Create models
    print("Creating models...")
    generator, discriminator = create_esrgan_model(
        scale=config.data.scale,
        num_feat=config.model.num_feat,
        num_block=config.model.num_block
    )
    
    generator.to(device)
    discriminator.to(device)
    
    # Create loss functions
    print("Creating loss functions...")
    loss_config = {
        'pixel_weight': config.loss.pixel_weight,
        'perceptual_weight': config.loss.perceptual_weight,
        'ssim_weight': config.loss.ssim_weight,
        'lpips_weight': config.loss.lpips_weight,
        'adversarial_weight': config.loss.adversarial_weight,
        'gan_type': config.loss.gan_type
    }
    generator_loss, discriminator_loss = create_loss_functions(loss_config)
    generator_loss.to(device)
    discriminator_loss.to(device)
    
    # Create optimizers
    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=config.train.lr_g,
        betas=(config.train.beta1, config.train.beta2)
    )
    
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=config.train.lr_d,
        betas=(config.train.beta1, config.train.beta2)
    )
    
    # Learning rate schedulers
    scheduler_g = torch.optim.lr_scheduler.MultiStepLR(
        optimizer_g,
        milestones=config.train.lr_milestones,
        gamma=config.train.lr_gamma
    )
    
    scheduler_d = torch.optim.lr_scheduler.MultiStepLR(
        optimizer_d,
        milestones=config.train.lr_milestones,
        gamma=config.train.lr_gamma
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume or (config.output.resume and os.path.exists(config.output.resume)):
        resume_path = args.resume if args.resume else config.output.resume
        
        # Type-safe check for resume_path
        if resume_path is not None:
            print(f"Resuming from {resume_path}...")
            checkpoint = torch.load(resume_path, map_location=device)
            
            generator.load_state_dict(checkpoint['model_state_dict'])
            optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
            optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
            scheduler_g.load_state_dict(checkpoint['scheduler_g_state_dict'])
            scheduler_d.load_state_dict(checkpoint['scheduler_d_state_dict'])
            
            start_epoch = checkpoint['epoch'] + 1
            
            # Restore metrics history
            if 'metrics_history' in checkpoint:
                monitor.metrics_history = checkpoint['metrics_history']
    
    # Training loop
    print("Starting training...")
    best_psnr = 0.0
    
    for epoch in range(start_epoch, config.train.num_epochs):
        # Training phase
        generator.train()
        discriminator.train()
        
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        
        for i, (lr_imgs, hr_imgs) in enumerate(train_loader):
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)
            
            # Train Discriminator
            optimizer_d.zero_grad()
            
            with torch.no_grad():
                fake_imgs = generator(lr_imgs)
            
            d_real = discriminator(hr_imgs)
            d_fake = discriminator(fake_imgs.detach())
            
            d_losses = discriminator_loss(d_real, d_fake)
            d_loss = d_losses['total']
            
            d_loss.backward()
            optimizer_d.step()
            
            # Train Generator
            optimizer_g.zero_grad()
            
            fake_imgs = generator(lr_imgs)
            
            g_losses = generator_loss(fake_imgs, hr_imgs, discriminator)
            g_loss = g_losses['total']
            
            g_loss.backward()
            optimizer_g.step()
            
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            
        # Average losses
        avg_g_loss = epoch_g_loss / len(train_loader)
        avg_d_loss = epoch_d_loss / len(train_loader)
        
        # Validation phase
        if val_loader and epoch % 5 == 0:  # Validate every 5 epochs
            generator.eval()
            total_psnr = 0.0
            total_ssim = 0.0
            
            with torch.no_grad():
                for j, (lr_imgs, hr_imgs) in enumerate(val_loader):
                    lr_imgs = lr_imgs.to(device)
                    hr_imgs = hr_imgs.to(device)
                    
                    sr_imgs = generator(lr_imgs)
                    
                    # Calculate metrics
                    for k in range(sr_imgs.size(0)):
                        # Get PSNR and SSIM values
                        psnr_val = calculate_psnr(sr_imgs[k:k+1], hr_imgs[k:k+1])
                        ssim_val = calculate_ssim(sr_imgs[k:k+1], hr_imgs[k:k+1])
                        
                        # Ensure values are floats
                        # Handle case where psnr_val or ssim_val might be a tuple/array
                        if isinstance(psnr_val, (tuple, list, np.ndarray)):
                            psnr_val = float(psnr_val[0])
                        else:
                            psnr_val = float(psnr_val)
                        
                        if isinstance(ssim_val, (tuple, list, np.ndarray)):
                            ssim_val = float(ssim_val[0])
                        else:
                            ssim_val = float(ssim_val)
                        
                        total_psnr += psnr_val
                        total_ssim += ssim_val
                    
                    # Save sample images
                    if j == 0 and epoch % 10 == 0:  # Save samples every 10 epochs
                        monitor.save_sample_images(lr_imgs, hr_imgs, sr_imgs, epoch)
            
            # Calculate dataset length safely using type-safe pattern
            try:
                if hasattr(val_loader, 'dataset') and val_loader.dataset is not None:
                    # Use getattr pattern to safely check for __len__ method existence
                    dataset = val_loader.dataset
                    dataset_len_method = getattr(dataset, '__len__', None)
                    if dataset_len_method is not None:
                        dataset_len = dataset_len_method()
                    else:
                        # Fallback to estimate based on batch size and loader length
                        batch_size = getattr(val_loader, 'batch_size', 1)
                        dataset_len = len(val_loader) * batch_size
                else:
                    # Fallback to estimate based on batch size and loader length
                    batch_size = getattr(val_loader, 'batch_size', 1)
                    dataset_len = len(val_loader) * batch_size
            except (AttributeError, TypeError, NotImplementedError):
                # Final fallback
                batch_size = getattr(val_loader, 'batch_size', 1)
                dataset_len = len(val_loader) * batch_size
            
            avg_psnr = total_psnr / dataset_len
            avg_ssim = total_ssim / dataset_len
            
            # Check if best model
            is_best = avg_psnr > best_psnr
            if is_best:
                best_psnr = avg_psnr
        else:
            avg_psnr = None
            avg_ssim = None
            is_best = False
        
        # Update learning rates
        scheduler_g.step()
        scheduler_d.step()
        
        # Update monitor
        current_lr_g = scheduler_g.get_last_lr()[0]
        current_lr_d = scheduler_d.get_last_lr()[0]
        
        # Update monitor
        monitor.update_metrics(
            epoch=epoch,
            g_loss=avg_g_loss,
            d_loss=avg_d_loss,
            psnr=avg_psnr,
            ssim=avg_ssim,
            lr_g=current_lr_g,
            lr_d=current_lr_d
        )
        
        # Save checkpoint
        monitor.save_checkpoint(
            generator, optimizer_g, optimizer_d, epoch, is_best=is_best
        )
        
        # Print progress
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: G_loss={avg_g_loss:.4f}, D_loss={avg_d_loss:.4f}", end="")
            if avg_psnr is not None:
                print(f", PSNR={avg_psnr:.2f}dB, SSIM={avg_ssim:.4f}", end="")
            print(f", LR_G={current_lr_g:.2e}")
    
    # Finalize
    monitor.close()
    print("Training completed!")

if __name__ == "__main__":
    main()