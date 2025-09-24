@echo off

REM Example training script for Thermal Image Super-Resolution ESRGAN

REM Create dataset directory structure
echo Creating dataset structure...
python -c "from data.dataset_utils import create_dataset_structure; create_dataset_structure()"

REM Prepare dataset
echo Preparing dataset...
python data/prepare_dataset.py ^
    --input_dir C:\Users\DELL\OneDrive\Desktop\Qoder_thermla\thermal_imagenet ^
    --output_dir data/dataset ^
    --scale_factor 4 ^
    --target_size 512 512

REM Train model using default configuration
echo Training model...
python train_esrgan.py ^
    --config configs/default_config.yaml ^
    --data_dir data/dataset ^
    --prepare_data

REM Or resume from checkpoint
echo Resuming training from checkpoint...
REM python train_esrgan.py ^
REM     --config configs/default_config.yaml ^
REM     --data_dir data/dataset ^
REM     --resume outputs/default/checkpoints/latest.pth

echo Training example completed!