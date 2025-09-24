import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import io
import os
import tempfile
import time

from models.esrgan import create_esrgan_model
from utils.visualize import create_thermal_colormap
from utils.metrics import calculate_psnr, calculate_ssim


class ThermalSRApp:
    """Streamlit app for thermal image super-resolution."""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scale_factor = 4
        
    def load_model(self, model_path):
        """Load the trained model."""
        try:
            # Create generator
            generator, _ = create_esrgan_model(scale=self.scale_factor)
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if 'generator' in checkpoint:
                generator.load_state_dict(checkpoint['generator'])
            else:
                generator.load_state_dict(checkpoint)
            
            generator.to(self.device)
            generator.eval()
            
            self.model = generator
            return True
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return False
    
    def load_thermal_image(self, uploaded_file):
        """Load and preprocess thermal image."""
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            # Try different loading methods
            try:
                # For 16-bit thermal images
                img = cv2.imread(tmp_path, cv2.IMREAD_ANYDEPTH)
                if img is not None and img.dtype == np.uint16:
                    img = img.astype(np.float32)
                    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                    os.unlink(tmp_path)
                    return img
            except:
                pass
            
            try:
                # For standard formats
                img = cv2.imread(tmp_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = img.astype(np.float32) / 255.0
                    os.unlink(tmp_path)
                    return img
            except:
                pass
            
            # Fallback to PIL
            img = Image.open(tmp_path).convert('L')
            img = np.array(img).astype(np.float32) / 255.0
            os.unlink(tmp_path)
            return img
            
        except Exception as e:
            st.error(f"Error loading image: {str(e)}")
            return None
    
    def upscale_image(self, lr_img):
        """Upscale image using the loaded model."""
        if self.model is None:
            st.error("Model not loaded!")
            return None
        
        try:
            # Convert to tensor
            lr_tensor = torch.from_numpy(lr_img).unsqueeze(0).unsqueeze(0).to(self.device)
            
            # Inference
            with torch.no_grad():
                sr_tensor = self.model(lr_tensor)
            
            # Convert back to numpy
            sr_img = sr_tensor.squeeze().cpu().numpy()
            sr_img = np.clip(sr_img, 0, 1)
            
            return sr_img
            
        except Exception as e:
            st.error(f"Error during inference: {str(e)}")
            return None
    
    def create_comparison_plot(self, lr_img, sr_img):
        """Create side-by-side comparison plot."""
        thermal_cmap = create_thermal_colormap()
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # LR image
        axes[0].imshow(lr_img, cmap=thermal_cmap, vmin=0, vmax=1)
        axes[0].set_title(f'Input LR\n{lr_img.shape[1]}×{lr_img.shape[0]}')
        axes[0].axis('off')
        
        # SR image
        im = axes[1].imshow(sr_img, cmap=thermal_cmap, vmin=0, vmax=1)
        axes[1].set_title(f'Output SR\n{sr_img.shape[1]}×{sr_img.shape[0]}')
        axes[1].axis('off')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=axes, shrink=0.8, aspect=20)
        cbar.set_label('Temperature (Normalized)', rotation=270, labelpad=20)
        
        plt.tight_layout()
        
        # Convert to bytes for Streamlit
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        
        return buf
    
    def create_individual_plots(self, lr_img, sr_img):
        """Create individual plots for download."""
        thermal_cmap = create_thermal_colormap()
        plots = {}
        
        # LR plot
        plt.figure(figsize=(8, 6))
        plt.imshow(lr_img, cmap=thermal_cmap, vmin=0, vmax=1)
        plt.title('Input Low-Resolution Image')
        plt.axis('off')
        cbar = plt.colorbar(shrink=0.8, aspect=20)
        cbar.set_label('Temperature (Normalized)', rotation=270, labelpad=20)
        
        buf_lr = io.BytesIO()
        plt.savefig(buf_lr, format='png', dpi=150, bbox_inches='tight')
        buf_lr.seek(0)
        plots['lr'] = buf_lr
        plt.close()
        
        # SR plot
        plt.figure(figsize=(8, 6))
        plt.imshow(sr_img, cmap=thermal_cmap, vmin=0, vmax=1)
        plt.title('Output Super-Resolution Image')
        plt.axis('off')
        cbar = plt.colorbar(shrink=0.8, aspect=20)
        cbar.set_label('Temperature (Normalized)', rotation=270, labelpad=20)
        
        buf_sr = io.BytesIO()
        plt.savefig(buf_sr, format='png', dpi=150, bbox_inches='tight')
        buf_sr.seek(0)
        plots['sr'] = buf_sr
        plt.close()
        
        return plots


def main():
    st.set_page_config(
        page_title="Thermal Image Super-Resolution",
        page_icon="🌡️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🌡️ Thermal Image Super-Resolution")
    st.markdown("Upload a low-resolution thermal image to enhance it using deep learning!")
    
    # Initialize app
    if 'app' not in st.session_state:
        st.session_state.app = ThermalSRApp()
    
    app = st.session_state.app
    
    # Sidebar for model configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model loading section
        st.subheader("Model Settings")
        
        # Scale factor selection
        scale_factor = st.selectbox(
            "Scale Factor",
            options=[2, 4, 8],
            index=1,  # Default to 4x
            help="Super-resolution scale factor"
        )
        
        if scale_factor != app.scale_factor:
            app.scale_factor = scale_factor
            app.model = None  # Reset model when scale changes
        
        # Model file upload or path
        model_option = st.radio(
            "Model Source",
            ["Upload Model File", "Use Model Path"]
        )
        
        model_loaded = False
        
        if model_option == "Upload Model File":
            model_file = st.file_uploader(
                "Upload Model (.pth)",
                type=['pth'],
                help="Upload your trained ESRGAN model file"
            )
            
            if model_file is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pth') as tmp_file:
                    tmp_file.write(model_file.getvalue())
                    tmp_path = tmp_file.name
                
                if st.button("Load Model"):
                    with st.spinner("Loading model..."):
                        model_loaded = app.load_model(tmp_path)
                        if model_loaded:
                            st.success("Model loaded successfully!")
                        os.unlink(tmp_path)
        
        else:
            model_path = st.text_input(
                "Model Path",
                placeholder="outputs/checkpoints/best.pth",
                help="Path to your trained model file"
            )
            
            if model_path and st.button("Load Model"):
                with st.spinner("Loading model..."):
                    model_loaded = app.load_model(model_path)
                    if model_loaded:
                        st.success("Model loaded successfully!")
        
        # Device info
        st.subheader("System Info")
        st.info(f"Device: {app.device}")
        st.info(f"Model Status: {'✅ Loaded' if app.model is not None else '❌ Not Loaded'}")
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Image")
        
        uploaded_file = st.file_uploader(
            "Choose a thermal image",
            type=['png', 'jpg', 'jpeg', 'tiff', 'tif'],
            help="Upload a low-resolution thermal image"
        )
        
        if uploaded_file is not None:
            # Display uploaded image info
            st.info(f"📄 File: {uploaded_file.name}")
            st.info(f"📊 Size: {uploaded_file.size / 1024:.1f} KB")
            
            # Load and display the image
            lr_img = app.load_thermal_image(uploaded_file)
            
            if lr_img is not None:
                st.success(f"✅ Image loaded: {lr_img.shape[1]}×{lr_img.shape[0]} pixels")
                
                # Display original image with thermal colormap
                thermal_cmap = create_thermal_colormap()
                fig, ax = plt.subplots(figsize=(6, 4))
                im = ax.imshow(lr_img, cmap=thermal_cmap, vmin=0, vmax=1)
                ax.set_title('Input Low-Resolution Image')
                ax.axis('off')
                plt.colorbar(im, ax=ax, shrink=0.8)
                st.pyplot(fig)
                plt.close()
    
    with col2:
        st.header("🚀 Super-Resolution Result")
        
        if uploaded_file is not None and lr_img is not None:
            if app.model is None:
                st.warning("⚠️ Please load a model first!")
            else:
                if st.button("🔥 Enhance Image", type="primary"):
                    with st.spinner("Enhancing image..."):
                        start_time = time.time()
                        
                        # Perform super-resolution
                        sr_img = app.upscale_image(lr_img)
                        
                        if sr_img is not None:
                            elapsed_time = time.time() - start_time
                            
                            st.success(f"✅ Enhancement completed in {elapsed_time:.2f}s")
                            st.info(f"📊 Output size: {sr_img.shape[1]}×{sr_img.shape[0]} pixels")
                            
                            # Display enhanced image
                            fig, ax = plt.subplots(figsize=(6, 4))
                            im = ax.imshow(sr_img, cmap=thermal_cmap, vmin=0, vmax=1)
                            ax.set_title('Enhanced Super-Resolution Image')
                            ax.axis('off')
                            plt.colorbar(im, ax=ax, shrink=0.8)
                            st.pyplot(fig)
                            plt.close()
                            
                            # Store results in session state for comparison
                            st.session_state.lr_img = lr_img
                            st.session_state.sr_img = sr_img
        
        # Show comparison if both images are available
        if 'lr_img' in st.session_state and 'sr_img' in st.session_state:
            st.subheader("📊 Performance Metrics")
            
            lr_img_stored = st.session_state.lr_img
            sr_img_stored = st.session_state.sr_img
            
            # Calculate metrics (upscale LR for comparison)
            lr_upscaled = cv2.resize(lr_img_stored, 
                                   (sr_img_stored.shape[1], sr_img_stored.shape[0]), 
                                   interpolation=cv2.INTER_CUBIC)
            
            # Display metrics
            col_metric1, col_metric2 = st.columns(2)
            
            with col_metric1:
                st.metric("Scale Factor", f"{app.scale_factor}x")
                st.metric("Input Size", f"{lr_img_stored.shape[1]}×{lr_img_stored.shape[0]}")
            
            with col_metric2:
                st.metric("Output Size", f"{sr_img_stored.shape[1]}×{sr_img_stored.shape[0]}")
                improvement = (sr_img_stored.shape[0] * sr_img_stored.shape[1]) / (lr_img_stored.shape[0] * lr_img_stored.shape[1])
                st.metric("Resolution Improvement", f"{improvement:.1f}x")
    
    # Comparison section
    if 'lr_img' in st.session_state and 'sr_img' in st.session_state:
        st.header("🔍 Side-by-Side Comparison")
        
        # Create comparison plot
        comparison_plot = app.create_comparison_plot(
            st.session_state.lr_img, 
            st.session_state.sr_img
        )
        
        st.image(comparison_plot, use_column_width=True)
        
        # Download section
        st.header("💾 Download Results")
        
        col_download1, col_download2, col_download3 = st.columns(3)
        
        # Create individual plots for download
        plots = app.create_individual_plots(
            st.session_state.lr_img,
            st.session_state.sr_img
        )
        
        with col_download1:
            st.download_button(
                label="📥 Download Comparison",
                data=comparison_plot.getvalue(),
                file_name="thermal_comparison.png",
                mime="image/png"
            )
        
        with col_download2:
            st.download_button(
                label="📥 Download Input",
                data=plots['lr'].getvalue(),
                file_name="thermal_input.png",
                mime="image/png"
            )
        
        with col_download3:
            st.download_button(
                label="📥 Download Enhanced",
                data=plots['sr'].getvalue(),
                file_name="thermal_enhanced.png",
                mime="image/png"
            )
    
    # Information section
    with st.expander("ℹ️ About This Tool"):
        st.markdown("""
        ### Thermal Image Super-Resolution
        
        This tool uses an Enhanced Super-Resolution GAN (ESRGAN) specifically trained for thermal images to:
        
        - **Enhance Resolution**: Increase image resolution by 2x, 4x, or 8x
        - **Preserve Details**: Maintain thermal characteristics and temperature distributions
        - **Real-time Processing**: Fast inference for immediate results
        
        ### Supported Formats
        - PNG, JPG, JPEG, TIFF, TIF
        - Both 8-bit and 16-bit thermal images
        - Grayscale thermal data
        
        ### How to Use
        1. Load your trained model using the sidebar
        2. Upload a low-resolution thermal image
        3. Click "Enhance Image" to process
        4. Download the results
        
        ### Model Training
        To train your own model, use the training script:
        ```bash
        python train.py --lr_train_dir dataset/train/lr --hr_train_dir dataset/train/hr
        ```
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("Built with ❤️ using Streamlit and PyTorch")


if __name__ == "__main__":
    main()