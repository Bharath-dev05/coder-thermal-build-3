import os
import argparse
import time
import torch
import numpy as np
import cv2
from PIL import Image

from models.esrgan import create_esrgan_model
from utils.data_utils import preprocess_thermal_image, postprocess_thermal_image


class ThermalSuperResolutionInference:
    """Inference class for thermal image super-resolution."""
    
    def __init__(self, model_path, scale=4, device=None):
        """
        Initialize the inference model.
        
        Args:
            model_path: Path to the trained model checkpoint
            scale: Super-resolution scale factor
            device: Device to run inference on
        """
        self.scale = scale
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.generator = self._load_model(model_path)
        self.generator.to(self.device)
        self.generator.eval()
        
        print(f"Model loaded successfully on {self.device}")
        print(f"Scale factor: {self.scale}x")
    
    def _load_model(self, model_path):
        """Load the trained generator model."""
        # Create generator
        generator, _ = create_esrgan_model(scale=self.scale)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if 'generator' in checkpoint:
            generator.load_state_dict(checkpoint['generator'])
        else:
            generator.load_state_dict(checkpoint)
        
        return generator
    
    def upscale_image(self, lr_image_path, output_path=None, tile_size=None, tile_overlap=32):
        """
        Upscale a single thermal image.
        
        Args:
            lr_image_path: Path to low-resolution input image
            output_path: Path to save high-resolution output image
            tile_size: Size of tiles for processing large images (None for no tiling)
            tile_overlap: Overlap between tiles when using tiling
        
        Returns:
            numpy array of the super-resolved image
        """
        # Load and preprocess image
        lr_img = self._load_thermal_image(lr_image_path)
        original_h, original_w = lr_img.shape[:2]
        
        print(f"Input image size: {original_w}x{original_h}")
        
        # Process image (with or without tiling)
        if tile_size and (original_h > tile_size or original_w > tile_size):
            sr_img = self._upscale_with_tiling(lr_img, tile_size, tile_overlap)
        else:
            sr_img = self._upscale_single(lr_img)
        
        output_h, output_w = sr_img.shape[:2]
        print(f"Output image size: {output_w}x{output_h}")
        
        # Save output image
        if output_path:
            self._save_thermal_image(sr_img, output_path, lr_image_path)
            print(f"Super-resolved image saved to: {output_path}")
        
        return sr_img
    
    def _load_thermal_image(self, image_path):
        """Load thermal image with proper handling of different formats."""
        try:
            # Try loading as 16-bit thermal image first
            img = cv2.imread(image_path, cv2.IMREAD_ANYDEPTH)
            if img is not None and img.dtype == np.uint16:
                # Normalize to 0-1 range
                img = img.astype(np.float32)
                img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                return img
        except Exception as e:
            print(f"Failed to load as 16-bit: {e}")
        
        try:
            # Try standard grayscale loading
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = img.astype(np.float32) / 255.0
                return img
        except Exception as e:
            print(f"Failed to load as grayscale: {e}")
        
        # Fallback to PIL
        try:
            img = Image.open(image_path).convert('L')
            img = np.array(img).astype(np.float32) / 255.0
            return img
        except Exception as e:
            raise ValueError(f"Cannot load image {image_path}: {e}")
    
    def _upscale_single(self, lr_img):
        """Upscale a single image without tiling."""
        # Convert to tensor
        lr_tensor = torch.from_numpy(lr_img).unsqueeze(0).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            sr_tensor = self.generator(lr_tensor)
        
        # Convert back to numpy
        sr_img = sr_tensor.squeeze().cpu().numpy()
        sr_img = np.clip(sr_img, 0, 1)
        
        return sr_img
    
    def _upscale_with_tiling(self, lr_img, tile_size, tile_overlap):
        """Upscale image using tiling for large images."""
        h, w = lr_img.shape
        sr_h, sr_w = h * self.scale, w * self.scale
        
        # Initialize output image
        sr_img = np.zeros((sr_h, sr_w), dtype=np.float32)
        count_map = np.zeros((sr_h, sr_w), dtype=np.float32)
        
        # Calculate tile positions
        tile_step = tile_size - tile_overlap
        
        for y in range(0, h, tile_step):
            for x in range(0, w, tile_step):
                # Extract tile
                y_end = min(y + tile_size, h)
                x_end = min(x + tile_size, w)
                
                lr_tile = lr_img[y:y_end, x:x_end]
                
                # Pad tile if necessary
                pad_h = tile_size - lr_tile.shape[0]
                pad_w = tile_size - lr_tile.shape[1]
                
                if pad_h > 0 or pad_w > 0:
                    lr_tile = np.pad(lr_tile, ((0, pad_h), (0, pad_w)), mode='reflect')
                
                # Upscale tile
                sr_tile = self._upscale_single(lr_tile)
                
                # Remove padding from output
                if pad_h > 0 or pad_w > 0:
                    sr_tile = sr_tile[:sr_tile.shape[0] - pad_h * self.scale,
                                    :sr_tile.shape[1] - pad_w * self.scale]
                
                # Place tile in output image
                sr_y = y * self.scale
                sr_x = x * self.scale
                sr_y_end = sr_y + sr_tile.shape[0]
                sr_x_end = sr_x + sr_tile.shape[1]
                
                sr_img[sr_y:sr_y_end, sr_x:sr_x_end] += sr_tile
                count_map[sr_y:sr_y_end, sr_x:sr_x_end] += 1
        
        # Average overlapping regions
        sr_img = np.divide(sr_img, count_map, out=np.zeros_like(sr_img), where=count_map != 0)
        
        return sr_img
    
    def _save_thermal_image(self, sr_img, output_path, input_path):
        """Save super-resolved thermal image."""
        # Get original image info for format decision
        try:
            original_img = cv2.imread(input_path, cv2.IMREAD_ANYDEPTH)
            is_16bit = original_img is not None and original_img.dtype == np.uint16
        except:
            is_16bit = False
        
        if is_16bit:
            # Save as 16-bit
            # Assuming thermal images have meaningful range, we scale back
            sr_img_16bit = (sr_img * 65535).astype(np.uint16)
            cv2.imwrite(output_path, sr_img_16bit)
        else:
            # Save as 8-bit
            sr_img_8bit = (sr_img * 255).astype(np.uint8)
            cv2.imwrite(output_path, sr_img_8bit)
    
    def upscale_folder(self, input_folder, output_folder, tile_size=None, file_extensions=None):
        """
        Upscale all images in a folder.
        
        Args:
            input_folder: Folder containing low-resolution images
            output_folder: Folder to save high-resolution images
            tile_size: Size of tiles for processing large images
            file_extensions: List of file extensions to process
        """
        if file_extensions is None:
            file_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp']
        
        # Create output folder
        os.makedirs(output_folder, exist_ok=True)
        
        # Get list of images
        image_files = []
        for ext in file_extensions:
            image_files.extend([f for f in os.listdir(input_folder) 
                               if f.lower().endswith(ext.lower())])
        
        image_files = sorted(list(set(image_files)))
        
        if not image_files:
            print(f"No images found in {input_folder}")
            return
        
        print(f"Found {len(image_files)} images to process")
        
        # Process each image
        total_time = 0
        for i, filename in enumerate(image_files):
            input_path = os.path.join(input_folder, filename)
            
            # Generate output filename
            name, ext = os.path.splitext(filename)
            output_filename = f"{name}_sr{ext}"
            output_path = os.path.join(output_folder, output_filename)
            
            print(f"\nProcessing {i+1}/{len(image_files)}: {filename}")
            
            start_time = time.time()
            try:
                self.upscale_image(input_path, output_path, tile_size)
                elapsed = time.time() - start_time
                total_time += elapsed
                print(f"Processing time: {elapsed:.2f}s")
            except Exception as e:
                print(f"Error processing {filename}: {e}")
        
        avg_time = total_time / len(image_files)
        print(f"\nProcessing completed!")
        print(f"Total time: {total_time:.2f}s")
        print(f"Average time per image: {avg_time:.2f}s")
    
    def benchmark(self, test_image_path, num_runs=5):
        """Benchmark inference speed."""
        print(f"Benchmarking with {num_runs} runs...")
        
        lr_img = self._load_thermal_image(test_image_path)
        h, w = lr_img.shape
        
        # Warm up
        for _ in range(2):
            _ = self._upscale_single(lr_img)
        
        # Benchmark
        times = []
        for i in range(num_runs):
            start_time = time.time()
            _ = self._upscale_single(lr_img)
            elapsed = time.time() - start_time
            times.append(elapsed)
            print(f"Run {i+1}: {elapsed:.3f}s")
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        print(f"\nBenchmark Results:")
        print(f"Input size: {w}x{h}")
        print(f"Output size: {w*self.scale}x{h*self.scale}")
        print(f"Average time: {avg_time:.3f} ± {std_time:.3f}s")
        print(f"FPS: {1/avg_time:.2f}")


def main():
    parser = argparse.ArgumentParser(description='Thermal Image Super-Resolution Inference')
    
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input image or folder')
    parser.add_argument('--output', type=str, required=True,
                        help='Path to output image or folder')
    parser.add_argument('--scale', type=int, default=4, choices=[2, 4, 8],
                        help='Super-resolution scale factor')
    parser.add_argument('--tile_size', type=int, default=None,
                        help='Tile size for processing large images')
    parser.add_argument('--tile_overlap', type=int, default=32,
                        help='Overlap between tiles')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to run inference on (cuda/cpu)')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run benchmark on the input image')
    
    args = parser.parse_args()
    
    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create inference object
    inference = ThermalSuperResolutionInference(
        model_path=args.model,
        scale=args.scale,
        device=device
    )
    
    # Run benchmark if requested
    if args.benchmark:
        if os.path.isfile(args.input):
            inference.benchmark(args.input)
        else:
            print("Benchmark requires a single input image file")
        return
    
    # Process input
    if os.path.isfile(args.input):
        # Single image
        inference.upscale_image(
            lr_image_path=args.input,
            output_path=args.output,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap
        )
    elif os.path.isdir(args.input):
        # Folder of images
        inference.upscale_folder(
            input_folder=args.input,
            output_folder=args.output,
            tile_size=args.tile_size
        )
    else:
        print(f"Input path {args.input} does not exist")


if __name__ == '__main__':
    main()