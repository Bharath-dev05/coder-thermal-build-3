#!/bin/bash

# Example training script for Thermal Image Super-Resolution ESRGAN

# Create dataset directory structure
echo "Creating dataset structure..."
python -c "from data.dataset_utils import create_dataset_structure; create_dataset_structure()"

# Prepare dataset (replace /path/to/thermal/images with your actual thermal image directory)
echo "Preparing dataset..."
python data/prepare_dataset.py \\n    --input_dir C:/Users/DELL/OneDrive/Desktop/Qoder_thermla/thermal_imagenet \\n    --output_dir data/dataset \\n    --scale_factor 4 \\n    --target_size 512 512

# Train model using default configuration
echo "Training model..."
python train_esrgan.py \\n    --config configs/default_config.yaml \\n    --data_dir data/dataset \\n    --prepare_data

# Or resume from checkpoint
echo "Resuming training from checkpoint..."
# python train_esrgan.py \\n#     --config configs/default_config.yaml \\n    # --data_dir data/dataset \\n    # --resume outputs/default/checkpoints/latest.pth

echo "Training example completed!"