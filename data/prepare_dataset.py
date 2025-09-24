import os
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import cv2
from tqdm import tqdm

# Import our dataset utilities
from data.dataset_utils import create_dataset_structure, verify_dataset_pairs, print_dataset_report

def resize_thermal_image(image: np.ndarray, scale_factor: int, interpolation=cv2.INTER_CUBIC) -> np.ndarray:
    """
    Resize thermal image with proper interpolation.
    
    Args:
        image: Input thermal image (H, W)
        scale_factor: Scale factor for resizing
        interpolation: OpenCV interpolation method
    
    Returns:
        Resized thermal image
    """
    h, w = image.shape[:2]
    new_h, new_w = h // scale_factor, w // scale_factor
    
    # Ensure dimensions are divisible by scale factor
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    
    return resized

def generate_lr_hr_pair(hr_image: np.ndarray, scale_factor: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate LR/HR pair from a single HR image.
    
    Args:
        hr_image: High-resolution thermal image
        scale_factor: Downscaling factor (default 4x)
    
    Returns:
        Tuple of (lr_image, hr_image) where lr_image is downsampled version
    """
    # Generate LR image by downsampling
    lr_image = resize_thermal_image(hr_image, scale_factor, cv2.INTER_CUBIC)
    
    # Upsample LR back to HR size for training (bicubic interpolation)
    lr_upsampled = cv2.resize(lr_image, (hr_image.shape[1], hr_image.shape[0]), 
                             interpolation=cv2.INTER_CUBIC)
    
    return lr_upsampled, hr_image

def process_thermal_image(image_path: str, output_dir: str, scale_factor: int = 4,
                         target_size: Optional[Tuple[int, int]] = None) -> bool:
    """
    Process a single thermal image and save LR/HR pair.
    
    Args:
        image_path: Path to input thermal image
        output_dir: Base directory for output (should contain train/val/test subdirs)
        scale_factor: Scaling factor for super-resolution
        target_size: Optional (height, width) to resize images to
    
    Returns:
        True if processing successful, False otherwise
    """
    try:
        # Read image in grayscale mode (thermal images are single channel)
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        
        if image is None:
            print(f"Error: Could not read image {image_path}")
            return False
        
        # Handle different bit depths - convert to float32 for processing
        if image.dtype == np.uint16:
            # 16-bit thermal image
            image = image.astype(np.float32) / 65535.0
        elif image.dtype == np.uint8:
            # 8-bit image
            image = image.astype(np.float32) / 255.0
        else:
            # Other types - normalize
            image = image.astype(np.float32)
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        
        # Resize if target size specified
        if target_size is not None:
            image = cv2.resize(image, (target_size[1], target_size[0]), 
                             interpolation=cv2.INTER_AREA)
        
        # Generate LR/HR pair
        lr_image, hr_image = generate_lr_hr_pair(image, scale_factor)
        
        # Extract filename without extension
        filename = Path(image_path).stem
        
        # Determine split (train/val/test) based on path or use default
        # Default to train for now - in practice, you'd want a more sophisticated split
        split = "train"
        
        # Create output paths
        lr_output_path = Path(output_dir) / split / "lr" / f"{filename}.png"
        hr_output_path = Path(output_dir) / split / "hr" / f"{filename}.png"
        
        # Ensure directories exist
        lr_output_path.parent.mkdir(parents=True, exist_ok=True)
        hr_output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save images as 16-bit PNG for maximum precision
        cv2.imwrite(str(lr_output_path), (lr_image * 65535).astype(np.uint16))
        cv2.imwrite(str(hr_output_path), (hr_image * 65535).astype(np.uint16))
        
        return True
        
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        return False

def prepare_dataset(input_dir: str, output_dir: str = "data/dataset", 
                      scale_factor: int = 4, target_size: Optional[Tuple[int, int]] = None,
                      validation_split: float = 0.1, test_split: float = 0.1):
    """
    Prepare complete dataset from raw thermal images.
    
    Args:
        input_dir: Directory containing raw thermal images
        output_dir: Output directory for processed dataset
        scale_factor: Scaling factor for super-resolution
        target_size: Optional (height, width) to resize all images to
        validation_split: Fraction of data to use for validation
        test_split: Fraction of data to use for testing
    """
    print("Preparing thermal image dataset...")
    
    # Create dataset structure
    create_dataset_structure(output_dir)
    
    # Find all image files
    input_path = Path(input_dir)
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.tif']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(input_path.glob(ext))
        image_files.extend(input_path.rglob(ext))  # Include subdirectories
    
    if not image_files:
        print(f"No image files found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} image files")
    
    # Shuffle files for random split
    np.random.shuffle(image_files)
    
    # Calculate split sizes
    n_total = len(image_files)
    n_test = int(n_total * test_split)
    n_val = int(n_total * validation_split)
    n_train = n_total - n_val - n_test
    
    print(f"Dataset split:")
    print(f"  Training: {n_train} images")
    print(f"  Validation: {n_val} images")
    print(f"  Test: {n_test} images")
    
    # Process images with progress bar
    success_count = 0
    for i, img_path in enumerate(tqdm(image_files, desc="Processing images")):
        
        # Determine split
        if i < n_test:
            split = "test"
        elif i < n_test + n_val:
            split = "val"
        else:
            split = "train"
        
        # Update output directory for this split
        file_output_dir = str(Path(output_dir))
        
        # Process image
        if process_thermal_image(str(img_path), file_output_dir, scale_factor, target_size):
            success_count += 1
    
    print(f"\nDataset preparation completed!")
    print(f"Successfully processed {success_count}/{len(image_files)} images")
    
    # Print dataset report
    print_dataset_report(output_dir)