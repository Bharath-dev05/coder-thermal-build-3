import os
import argparse
import torch
from torch.utils.data import DataLoader

from models.esrgan import create_esrgan_model
from utils.data_utils import ThermalImageDataset
from utils.metrics import MetricsCalculator
from utils.visualize import save_comparison_images, create_inference_visualization


class ThermalSREvaluator:
    """Evaluation class for thermal super-resolution model."""
    
    def __init__(self, model_path, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.generator, _ = create_esrgan_model()
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'generator' in checkpoint:
            self.generator.load_state_dict(checkpoint['generator'])
        else:
            self.generator.load_state_dict(checkpoint)
        
        self.generator.to(self.device)
        self.generator.eval()
        
        print(f"Model loaded on {self.device}")
    
    def evaluate_dataset(self, lr_dir, hr_dir, output_dir, scale=4):
        """Evaluate model on a dataset."""
        # Create dataset
        dataset = ThermalImageDataset(
            lr_dir=lr_dir,
            hr_dir=hr_dir,
            patch_size=0,  # Use full images
            scale_factor=scale,
            augment=False
        )
        
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
        
        # Create metrics calculator
        metrics_calc = MetricsCalculator(self.device)
        
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'results'), exist_ok=True)
        
        print(f"Evaluating {len(dataset)} images...")
        
        with torch.no_grad():
            for i, (lr_img, hr_img) in enumerate(dataloader):
                lr_img = lr_img.to(self.device)
                hr_img = hr_img.to(self.device)
                
                # Generate super-resolved image
                sr_img = self.generator(lr_img)
                
                # Update metrics
                metrics_calc.update(sr_img, hr_img)
                
                # Save comparison for first few images
                if i < 10:
                    save_path = os.path.join(output_dir, 'results', f'comparison_{i:03d}.png')
                    save_comparison_images(lr_img, hr_img, sr_img, save_path, max_images=1)
                
                if (i + 1) % 10 == 0:
                    print(f"Processed {i + 1}/{len(dataset)} images")
        
        # Get final metrics
        final_metrics = metrics_calc.compute()
        summary = metrics_calc.get_summary()
        
        # Save results
        results_file = os.path.join(output_dir, 'evaluation_results.txt')
        with open(results_file, 'w') as f:
            f.write(summary)
        
        print(f"\nEvaluation completed!")
        print(summary)
        print(f"Results saved to {output_dir}")
        
        return final_metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate Thermal Super-Resolution Model')
    
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--lr_dir', type=str, required=True,
                        help='Directory containing low-resolution test images')
    parser.add_argument('--hr_dir', type=str, required=True,
                        help='Directory containing high-resolution test images')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                        help='Directory to save evaluation results')
    parser.add_argument('--scale', type=int, default=4, choices=[2, 4, 8],
                        help='Super-resolution scale factor')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to run evaluation on (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create evaluator and run evaluation
    evaluator = ThermalSREvaluator(args.model, device)
    evaluator.evaluate_dataset(args.lr_dir, args.hr_dir, args.output_dir, args.scale)


if __name__ == '__main__':
    main()