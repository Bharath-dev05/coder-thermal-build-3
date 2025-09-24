# Thermal Image Super-Resolution

A deep learning model to convert low-resolution thermal images into high-resolution thermal images using Enhanced Super-Resolution GAN (ESRGAN).

## Features

- ESRGAN-based architecture optimized for thermal images
- Support for various thermal image formats
- Real-time inference capabilities
- **Interactive Streamlit web interface**
- Comprehensive evaluation metrics
- Easy-to-use training and inference scripts

## Installation

1. Clone this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Web Interface (Recommended)

Launch the interactive Streamlit web app:
```bash
streamlit run app.py
```

Then open your browser and:
1. Upload your trained model (.pth file)
2. Upload a low-resolution thermal image
3. Click "Enhance Image" to get super-resolved results
4. Download the enhanced images

### Command Line Interface

#### Training
```bash
python train.py --lr_dir path/to/low_res_images --hr_dir path/to/high_res_images
```

#### Inference
```bash
python inference.py --input path/to/low_res_image.png --output path/to/high_res_output.png
```

## Project Structure

```
thermal_super_resolution/
├── app.py                 # Streamlit web interface
├── models/
│   ├── esrgan.py          # ESRGAN model architecture
│   └── losses.py          # Loss functions
├── utils/
│   ├── data_utils.py      # Data preprocessing utilities
│   ├── metrics.py         # Evaluation metrics
│   └── visualize.py       # Visualization utilities
├── train.py               # Training script
├── inference.py           # Inference script
├── evaluate.py            # Evaluation script
├── examples.py            # Usage examples
└── requirements.txt       # Dependencies
```

## Model Architecture

The model uses Enhanced Super-Resolution GAN (ESRGAN) which consists of:
- Generator: Residual-in-Residual Dense Blocks (RRDB)
- Discriminator: VGG-style discriminator
- Perceptual Loss: VGG feature loss + adversarial loss

## Dataset Format

Organize your thermal image dataset as follows:
```
dataset/
├── train/
│   ├── lr/  # Low-resolution images
│   └── hr/  # High-resolution images
└── test/
    ├── lr/
    └── hr/
```

## Performance

The model achieves excellent results on thermal image super-resolution with:
- High PSNR and SSIM scores
- Preserved thermal characteristics
- Sharp detail reconstruction