import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import torch
import cv2


def create_thermal_colormap():
    """Create a thermal colormap for visualization."""
    colors = ['black', 'purple', 'blue', 'cyan', 'green', 'yellow', 'orange', 'red', 'white']
    thermal_cmap = LinearSegmentedColormap.from_list('thermal', colors, N=256)
    return thermal_cmap


def save_comparison_images(lr_imgs, hr_imgs, sr_imgs, save_path, max_images=4):
    """Save comparison images showing LR, HR, and SR side by side."""
    # Convert tensors to numpy
    if torch.is_tensor(lr_imgs):
        lr_imgs = lr_imgs.detach().cpu().numpy()
    if torch.is_tensor(hr_imgs):
        hr_imgs = hr_imgs.detach().cpu().numpy()
    if torch.is_tensor(sr_imgs):
        sr_imgs = sr_imgs.detach().cpu().numpy()
    
    num_images = min(lr_imgs.shape[0], max_images)
    fig, axes = plt.subplots(num_images, 3, figsize=(12, 4 * num_images))
    if num_images == 1:
        axes = axes.reshape(1, -1)
    
    thermal_cmap = create_thermal_colormap()
    
    for i in range(num_images):
        lr_img = np.squeeze(lr_imgs[i])
        hr_img = np.squeeze(hr_imgs[i])
        sr_img = np.squeeze(sr_imgs[i])
        
        axes[i, 0].imshow(lr_img, cmap=thermal_cmap, vmin=0, vmax=1)
        axes[i, 0].set_title(f'LR Input {i+1}')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(hr_img, cmap=thermal_cmap, vmin=0, vmax=1)
        axes[i, 1].set_title(f'HR Ground Truth {i+1}')
        axes[i, 1].axis('off')
        
        im = axes[i, 2].imshow(sr_img, cmap=thermal_cmap, vmin=0, vmax=1)
        axes[i, 2].set_title(f'SR Output {i+1}')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    cbar = plt.colorbar(im, ax=axes, shrink=0.8, aspect=20)
    cbar.set_label('Temperature (Normalized)', rotation=270, labelpad=20)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_thermal_image_with_colorbar(image, save_path, title=None):
    """Save thermal image with colorbar."""
    if torch.is_tensor(image):
        image = image.detach().cpu().numpy()
    
    image = np.squeeze(image)
    thermal_cmap = create_thermal_colormap()
    
    plt.figure(figsize=(8, 6))
    im = plt.imshow(image, cmap=thermal_cmap, vmin=0, vmax=1)
    
    if title:
        plt.title(title)
    
    plt.axis('off')
    cbar = plt.colorbar(im, shrink=0.8, aspect=20)
    cbar.set_label('Temperature (Normalized)', rotation=270, labelpad=20)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_inference_visualization(input_path, output_path, save_path):
    """Create visualization for inference results."""
    lr_img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    sr_img = cv2.imread(output_path, cv2.IMREAD_GRAYSCALE)
    
    if lr_img is None or sr_img is None:
        print("Failed to load images for visualization")
        return
    
    lr_img = lr_img.astype(np.float32) / 255.0
    sr_img = sr_img.astype(np.float32) / 255.0
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    thermal_cmap = create_thermal_colormap()
    
    axes[0].imshow(lr_img, cmap=thermal_cmap, vmin=0, vmax=1)
    axes[0].set_title(f'Input LR\n{lr_img.shape[1]}×{lr_img.shape[0]}')
    axes[0].axis('off')
    
    im = axes[1].imshow(sr_img, cmap=thermal_cmap, vmin=0, vmax=1)
    axes[1].set_title(f'Output SR\n{sr_img.shape[1]}×{sr_img.shape[0]}')
    axes[1].axis('off')
    
    cbar = plt.colorbar(im, ax=axes, shrink=0.8, aspect=20)
    cbar.set_label('Temperature (Normalized)', rotation=270, labelpad=20)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    print("Visualization utilities created successfully!")