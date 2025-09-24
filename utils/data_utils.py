import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
from PIL import Image
import torchvision.transforms as transforms
from typing import Tuple, Optional, List
import random
import warnings


class ThermalImageDataset(Dataset):
    """Dataset class for thermal image super-resolution pairs."""
    
    def __init__(self, data_dir: str, split: str = 'train', patch_size: int = 128, 
                 scale_factor: int = 4, augment: bool = True):
        """
        Initialize thermal image dataset.
        
        Args:
            data_dir: Root directory of the dataset (containing train/val/test subdirs)
            split: Dataset split ('train', 'val', or 'test')
            patch_size: Size of patches to extract for training
            scale_factor: Super-resolution scale factor
            augment: Whether to apply data augmentation
        """
        self.data_dir = data_dir
        self.split = split
        self.patch_size = patch_size
        self.scale_factor = scale_factor
        self.augment = augment
        
        # Construct LR and HR directory paths based on standard structure
        self.lr_dir = os.path.join(data_dir, split, 'lr')
        self.hr_dir = os.path.join(data_dir, split, 'hr')
        
        # Verify directories exist
        if not os.path.exists(self.lr_dir):
            raise FileNotFoundError(f"LR directory not found: {self.lr_dir}")
        if not os.path.exists(self.hr_dir):
            raise FileNotFoundError(f"HR directory not found: {self.hr_dir}")
        
        # Get list of image files
        self.lr_files = sorted([f for f in os.listdir(self.lr_dir) 
                               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.tif'))])
        self.hr_files = sorted([f for f in os.listdir(self.hr_dir) 
                               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.tif'))])
        
        # Verify pairing
        lr_stems = [os.path.splitext(f)[0] for f in self.lr_files]
        hr_stems = [os.path.splitext(f)[0] for f in self.hr_files]
        
        missing_lr = set(hr_stems) - set(lr_stems)
        missing_hr = set(lr_stems) - set(hr_stems)
        
        if missing_lr or missing_hr:
            error_msg = "Dataset pairing errors:\n"
            if missing_lr:
                error_msg += f"  Missing LR images for HR: {list(missing_lr)[:5]} {'...' if len(missing_lr) > 5 else ''}\n"
            if missing_hr:
                error_msg += f"  Missing HR images for LR: {list(missing_hr)[:5]} {'...' if len(missing_hr) > 5 else ''}\n"
            error_msg += "Ensure LR and HR images have matching filenames (excluding extension)."
            raise ValueError(error_msg)
        
        if len(self.lr_files) != len(self.hr_files):
            warnings.warn(f"Number of LR ({len(self.lr_files)}) and HR ({len(self.hr_files)}) images differ", RuntimeWarning)
    
    def __len__(self):
        return len(self.lr_files)
    
    def __getitem__(self, idx):
        # Load images
        lr_path = os.path.join(self.lr_dir, self.lr_files[idx])
        hr_path = os.path.join(self.hr_dir, self.hr_files[idx])
        
        lr_img = self.load_thermal_image(lr_path)
        hr_img = self.load_thermal_image(hr_path)
        
        # Ensure proper dimensions
        if len(lr_img.shape) == 2:
            lr_img = np.expand_dims(lr_img, axis=2)
        if len(hr_img.shape) == 2:
            hr_img = np.expand_dims(hr_img, axis=2)
        
        # Extract patches during training
        if self.patch_size > 0:
            lr_img, hr_img = self.extract_patches(lr_img, hr_img)
        
        # Apply augmentation
        if self.augment:
            lr_img, hr_img = self.apply_augmentation(lr_img, hr_img)
        
        # Convert to tensors and normalize
        lr_tensor = self.to_tensor(lr_img)
        hr_tensor = self.to_tensor(hr_img)
        
        return lr_tensor, hr_tensor
    
    def load_thermal_image(self, path: str) -> np.ndarray:
        """Load and preprocess thermal image."""
        # Try loading as 16-bit first
        img = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
        if img is not None:
            # Normalize to 0-1 range
            img = img.astype(np.float32)
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            return img
        
        # For standard formats
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = img.astype(np.float32) / 255.0
            return img
        
        # Fallback to PIL
        pil_img = Image.open(path).convert('L')
        img = np.array(pil_img).astype(np.float32) / 255.0
        return img
    
    def extract_patches(self, lr_img: np.ndarray, hr_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract random patches from images."""
        hr_patch_size = self.patch_size
        lr_patch_size = self.patch_size // self.scale_factor
        
        # Get random coordinates
        hr_h, hr_w = hr_img.shape[:2]
        max_x = hr_w - hr_patch_size
        max_y = hr_h - hr_patch_size
        
        if max_x <= 0 or max_y <= 0:
            # If image is too small, resize
            hr_img = cv2.resize(hr_img, (hr_patch_size, hr_patch_size))
            lr_img = cv2.resize(lr_img, (lr_patch_size, lr_patch_size))
        else:
            x = random.randint(0, max_x)
            y = random.randint(0, max_y)
            
            # Extract HR patch
            hr_patch = hr_img[y:y+hr_patch_size, x:x+hr_patch_size]
            
            # Extract corresponding LR patch
            lr_x = x // self.scale_factor
            lr_y = y // self.scale_factor
            lr_patch = lr_img[lr_y:lr_y+lr_patch_size, lr_x:lr_x+lr_patch_size]
            
            hr_img = hr_patch
            lr_img = lr_patch
        
        return lr_img, hr_img
    
    def apply_augmentation(self, lr_img: np.ndarray, hr_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply data augmentation."""
        # Random horizontal flip
        if random.random() > 0.5:
            lr_img = np.fliplr(lr_img).copy()
            hr_img = np.fliplr(hr_img).copy()
        
        # Random vertical flip
        if random.random() > 0.5:
            lr_img = np.flipud(lr_img).copy()
            hr_img = np.flipud(hr_img).copy()
        
        # Random rotation (90, 180, 270 degrees)
        if random.random() > 0.5:
            k = random.randint(1, 3)
            lr_img = np.rot90(lr_img, k).copy()
            hr_img = np.rot90(hr_img, k).copy()
        
        return lr_img, hr_img
    
    def to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert numpy array to tensor."""
        if len(img.shape) == 2:
            img = np.expand_dims(img, axis=0)  # Add channel dimension
        else:
            img = np.transpose(img, (2, 0, 1))  # HWC to CHW
        
        return torch.from_numpy(img.copy()).float()


def create_dataloaders(data_dir: str, batch_size: int = 16, patch_size: int = 128,
                      scale_factor: int = 4, num_workers: int = 4) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    """Create training, validation, and test dataloaders from standardized dataset structure.
    
    Args:
        data_dir: Root directory of the dataset with standard structure
        batch_size: Batch size for training
        patch_size: Size of patches to extract for training
        scale_factor: Super-resolution scale factor
        num_workers: Number of workers for data loading
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    # Training dataset
    train_dataset = ThermalImageDataset(
        data_dir, 'train',
        patch_size=patch_size, 
        scale_factor=scale_factor, 
        augment=True
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Validation dataset
    val_loader = None
    val_dataset_path = os.path.join(data_dir, 'val')
    if os.path.exists(val_dataset_path):
        try:
            val_dataset = ThermalImageDataset(
                data_dir, 'val',
                patch_size=0,  # Use full images for validation
                scale_factor=scale_factor,
                augment=False
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=1,  # Process one image at a time for validation
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
        except (ValueError, FileNotFoundError) as e:
            print(f"Warning: Could not create validation loader: {e}")
    
    # Test dataset
    test_loader = None
    test_dataset_path = os.path.join(data_dir, 'test')
    if os.path.exists(test_dataset_path):
        try:
            test_dataset = ThermalImageDataset(
                data_dir, 'test',
                patch_size=0,  # Use full images for testing
                scale_factor=scale_factor,
                augment=False
            )
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=1,  # Process one image at a time for testing
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
        except (ValueError, FileNotFoundError) as e:
            print(f"Warning: Could not create test loader: {e}")
    
    return train_loader, val_loader, test_loader


def preprocess_thermal_image(image_path: str, target_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    """Preprocess a single thermal image for inference."""
    # Load image
    # Try loading as 16-bit first
    img = cv2.imread(image_path, cv2.IMREAD_ANYDEPTH)
    if img is not None:
        img = img.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    else:
        # Fallback to standard loading
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = img.astype(np.float32) / 255.0
        else:
            # Fallback to PIL
            pil_img = Image.open(image_path).convert('L')
            img = np.array(pil_img).astype(np.float32) / 255.0
    
    # Resize if needed
    if target_size:
        img = cv2.resize(img, target_size)
    
    # Add batch and channel dimensions
    img = np.expand_dims(img, axis=0)  # Add channel dimension
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    
    return torch.from_numpy(img).float()


def postprocess_thermal_image(tensor: torch.Tensor, output_path: str, 
                             original_range: Optional[Tuple[float, float]] = None):
    """Postprocess and save thermal image tensor."""
    # Convert to numpy
    img = tensor.squeeze().cpu().numpy()
    
    # Clip values to [0, 1]
    img = np.clip(img, 0, 1)
    
    # Convert to appropriate format for saving
    if original_range:
        # Restore original thermal range
        img = img * (original_range[1] - original_range[0]) + original_range[0]
        img = img.astype(np.uint16)
    else:
        # Save as 8-bit
        img = (img * 255).astype(np.uint8)
    
    # Save image
    cv2.imwrite(output_path, img)


def create_lr_from_hr(hr_dir: str, lr_dir: str, scale_factor: int = 4):
    """Create low-resolution images from high-resolution ones for training."""
    os.makedirs(lr_dir, exist_ok=True)
    
    hr_files = [f for f in os.listdir(hr_dir) 
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.tif'))]
    
    for filename in hr_files:
        hr_path = os.path.join(hr_dir, filename)
        lr_path = os.path.join(lr_dir, filename)
        
        # Load HR image
        hr_img = cv2.imread(hr_path, cv2.IMREAD_ANYDEPTH)
        if hr_img is None:
            hr_img = cv2.imread(hr_path, cv2.IMREAD_GRAYSCALE)
        
        if hr_img is not None:
            # Create LR image by downsampling
            h, w = hr_img.shape[:2]
            lr_size = (w // scale_factor, h // scale_factor)
            lr_img = cv2.resize(hr_img, lr_size, interpolation=cv2.INTER_CUBIC)
        
            # Save LR image
            cv2.imwrite(lr_path, lr_img)
    
    print(f"Created {len(hr_files)} low-resolution images in {lr_dir}")


if __name__ == "__main__":
    # Example usage
    print("Testing thermal image data utilities...")
    
    # Create sample directories (for testing)
    # os.makedirs("sample_data/train/lr", exist_ok=True)
    # os.makedirs("sample_data/train/hr", exist_ok=True)
    
    print("Data utilities created successfully!")