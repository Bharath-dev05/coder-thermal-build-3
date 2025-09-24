import numpy as np
import cv2
import os


def create_sample_thermal_images():
    """Create sample thermal images for testing the app."""
    
    # Create sample directory
    sample_dir = "sample_images"
    os.makedirs(sample_dir, exist_ok=True)
    
    # Create a synthetic thermal image
    # Simulate a thermal scene with hot spots
    height, width = 64, 64
    
    # Create base temperature field
    x, y = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
    
    # Add some thermal features
    thermal_img = np.zeros((height, width), dtype=np.float32)
    
    # Hot spot in center
    center_heat = np.exp(-((x**2 + y**2) * 3))
    thermal_img += center_heat * 0.8
    
    # Additional hot spots
    hot_spot1 = np.exp(-((x + 0.5)**2 + (y - 0.3)**2) * 8)
    hot_spot2 = np.exp(-((x - 0.4)**2 + (y + 0.4)**2) * 6)
    
    thermal_img += hot_spot1 * 0.6
    thermal_img += hot_spot2 * 0.4
    
    # Add some noise for realism
    noise = np.random.normal(0, 0.05, (height, width))
    thermal_img += noise
    
    # Normalize to 0-1 range
    thermal_img = np.clip(thermal_img, 0, 1)
    
    # Save as 8-bit image for easy testing
    thermal_8bit = (thermal_img * 255).astype(np.uint8)
    
    # Save different versions
    cv2.imwrite(os.path.join(sample_dir, "sample_thermal_lr.png"), thermal_8bit)
    
    # Create a higher resolution version
    thermal_hr = cv2.resize(thermal_8bit, (width * 4, height * 4), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(sample_dir, "sample_thermal_hr.png"), thermal_hr)
    
    # Create 16-bit version
    thermal_16bit = (thermal_img * 65535).astype(np.uint16)
    cv2.imwrite(os.path.join(sample_dir, "sample_thermal_16bit.tiff"), thermal_16bit)
    
    print(f"✅ Sample thermal images created in '{sample_dir}/' directory:")
    print(f"   - sample_thermal_lr.png (64x64, 8-bit)")
    print(f"   - sample_thermal_hr.png (256x256, 8-bit)")
    print(f"   - sample_thermal_16bit.tiff (64x64, 16-bit)")
    print(f"📝 Use these images to test the Streamlit app!")


if __name__ == "__main__":
    create_sample_thermal_images()