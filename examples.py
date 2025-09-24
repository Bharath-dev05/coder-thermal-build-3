#!/usr/bin/env python3
"""
Example usage scripts for Thermal Image Super-Resolution
"""

import os
import argparse
from utils.data_utils import create_lr_from_hr


def prepare_dataset_example():
    """Example of how to prepare dataset from high-resolution images."""
    
    print("=== Dataset Preparation Example ===")
    print("This example shows how to create a dataset from high-resolution thermal images.")
    
    # Example paths (adjust these to your actual paths)
    hr_train_dir = "dataset/train/hr"
    lr_train_dir = "dataset/train/lr"
    hr_val_dir = "dataset/val/hr"
    lr_val_dir = "dataset/val/lr"
    
    print(f"Creating LR images from HR images...")
    print(f"HR training dir: {hr_train_dir}")
    print(f"LR training dir: {lr_train_dir}")
    
    # Create directories
    os.makedirs(lr_train_dir, exist_ok=True)
    os.makedirs(lr_val_dir, exist_ok=True)
    
    # Create LR images (if HR directories exist)
    if os.path.exists(hr_train_dir):
        create_lr_from_hr(hr_train_dir, lr_train_dir, scale_factor=4)
    else:
        print(f"HR training directory {hr_train_dir} does not exist")
    
    if os.path.exists(hr_val_dir):
        create_lr_from_hr(hr_val_dir, lr_val_dir, scale_factor=4)
    else:
        print(f"HR validation directory {hr_val_dir} does not exist")


def training_example():
    """Example of how to train the model."""
    
    print("\n=== Training Example ===")
    print("Example command to train the thermal super-resolution model:")
    
    cmd = """
python train.py \\
    --lr_train_dir dataset/train/lr \\
    --hr_train_dir dataset/train/hr \\
    --lr_val_dir dataset/val/lr \\
    --hr_val_dir dataset/val/hr \\
    --num_epochs 1000 \\
    --batch_size 16 \\
    --patch_size 128 \\
    --scale 4 \\
    --lr_g 1e-4 \\
    --lr_d 1e-4 \\
    --output_dir ./outputs \\
    --pixel_weight 1.0 \\
    --perceptual_weight 1.0 \\
    --ssim_weight 0.5 \\
    --adversarial_weight 0.005
    """
    
    print(cmd)
    print("\nKey parameters:")
    print("- lr_train_dir: Directory with low-resolution training images")
    print("- hr_train_dir: Directory with high-resolution training images")
    print("- batch_size: Number of images per batch")
    print("- patch_size: Size of patches extracted during training")
    print("- scale: Super-resolution scale factor (2, 4, or 8)")
    print("- lr_g: Learning rate for generator")
    print("- lr_d: Learning rate for discriminator")


def inference_example():
    """Example of how to run inference."""
    
    print("\n=== Inference Examples ===")
    
    print("1. Single image inference:")
    cmd1 = """
python inference.py \\
    --model outputs/checkpoints/best.pth \\
    --input test_images/thermal_lr.png \\
    --output results/thermal_hr.png \\
    --scale 4
    """
    print(cmd1)
    
    print("\n2. Batch inference on folder:")
    cmd2 = """
python inference.py \\
    --model outputs/checkpoints/best.pth \\
    --input test_images/ \\
    --output results/ \\
    --scale 4 \\
    --tile_size 256
    """
    print(cmd2)
    
    print("\n3. Benchmark inference speed:")
    cmd3 = """
python inference.py \\
    --model outputs/checkpoints/best.pth \\
    --input test_images/thermal_lr.png \\
    --output results/thermal_hr.png \\
    --benchmark
    """
    print(cmd3)


def evaluation_example():
    """Example of how to evaluate the model."""
    
    print("\n=== Evaluation Example ===")
    print("Example command to evaluate the trained model:")
    
    cmd = """
python evaluate.py \\
    --model outputs/checkpoints/best.pth \\
    --lr_dir dataset/test/lr \\
    --hr_dir dataset/test/hr \\
    --output_dir evaluation_results \\
    --scale 4
    """
    
    print(cmd)
    print("\nThis will generate:")
    print("- Quantitative metrics (PSNR, SSIM, etc.)")
    print("- Visual comparisons of results")
    print("- Detailed evaluation report")


def web_interface_example():
    """Example of how to use the web interface."""
    
    print("\n=== Web Interface Usage ===")
    print("The easiest way to use the thermal super-resolution model:")
    
    steps = """
1. Launch the web app:
   streamlit run app.py
   
   OR use the demo launcher:
   python run_demo.py

2. The app will open in your browser at http://localhost:8501

3. In the sidebar:
   - Select scale factor (2x, 4x, or 8x)
   - Upload your trained model (.pth file) OR enter model path
   - Click "Load Model"

4. In the main area:
   - Upload a thermal image (PNG, JPG, TIFF, etc.)
   - Click "Enhance Image"
   - View the results and download enhanced images

5. Features:
   - Side-by-side comparison
   - Performance metrics
   - Thermal colormap visualization
   - Download individual or comparison images
   - Support for 8-bit and 16-bit thermal images
    """
    
    print(steps)
    print("\n📝 Note: You can test with sample images created by 'python create_samples.py'")


def dataset_structure_example():
    """Show the expected dataset structure."""
    
    print("\n=== Dataset Structure ===")
    print("Expected directory structure for training:")
    
    structure = """
thermal_dataset/
├── train/
│   ├── lr/          # Low-resolution training images
│   │   ├── img001.png
│   │   ├── img002.png
│   │   └── ...
│   └── hr/          # High-resolution training images
│       ├── img001.png
│       ├── img002.png
│       └── ...
├── val/
│   ├── lr/          # Low-resolution validation images
│   └── hr/          # High-resolution validation images
└── test/
    ├── lr/          # Low-resolution test images
    └── hr/          # High-resolution test images
    """
    
    print(structure)
    print("Supported image formats: PNG, JPG, JPEG, TIFF, TIF")
    print("Recommended: Use PNG or TIFF for thermal images to preserve data quality")


def quick_start_guide():
    """Provide a quick start guide."""
    
    print("=== Quick Start Guide ===")
    print("Follow these steps to get started with thermal image super-resolution:")
    
    steps = """
1. Install dependencies:
   pip install -r requirements.txt

2. Create sample images for testing:
   python create_samples.py

3. Launch the web interface (Recommended):
   streamlit run app.py
   OR
   python run_demo.py

4. Alternative: Train the model (command line):
   python train.py --lr_train_dir dataset/train/lr --hr_train_dir dataset/train/hr

5. Alternative: Run inference (command line):
   python inference.py --model outputs/checkpoints/best.pth --input input.png --output output.png

6. Evaluate results:
   python evaluate.py --model outputs/checkpoints/best.pth --lr_dir test/lr --hr_dir test/hr
    """
    
    print(steps)


def main():
    parser = argparse.ArgumentParser(description='Thermal Super-Resolution Examples')
    parser.add_argument('--example', type=str, 
                        choices=['dataset', 'training', 'inference', 'evaluation', 'structure', 'quickstart', 'webapp', 'all'],
                        default='all',
                        help='Which example to show')
    
    args = parser.parse_args()
    
    if args.example == 'all':
        quick_start_guide()
        web_interface_example()
        dataset_structure_example()
        prepare_dataset_example()
        training_example()
        inference_example()
        evaluation_example()
    elif args.example == 'dataset':
        prepare_dataset_example()
    elif args.example == 'training':
        training_example()
    elif args.example == 'inference':
        inference_example()
    elif args.example == 'evaluation':
        evaluation_example()
    elif args.example == 'structure':
        dataset_structure_example()
    elif args.example == 'quickstart':
        quick_start_guide()
    elif args.example == 'webapp':
        web_interface_example()


if __name__ == '__main__':
    main()