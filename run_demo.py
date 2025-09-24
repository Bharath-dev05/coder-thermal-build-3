#!/usr/bin/env python3
"""
Demo launcher for Thermal Image Super-Resolution Streamlit App
"""

import subprocess
import sys
import os


def check_dependencies():
    """Check if required dependencies are installed."""
    try:
        import streamlit
        import torch
        print("✅ Dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install dependencies: pip install -r requirements.txt")
        return False


def launch_app():
    """Launch the Streamlit app."""
    if not check_dependencies():
        return
    
    print("🚀 Launching Thermal Image Super-Resolution Web App...")
    print("📱 The app will open in your default browser")
    print("🛑 Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        # Launch Streamlit app
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.headless", "false",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"❌ Error launching app: {e}")


if __name__ == "__main__":
    print("🌡️ Thermal Image Super-Resolution Demo")
    print("=" * 40)
    
    # Check if we're in the right directory
    if not os.path.exists("app.py"):
        print("❌ app.py not found. Please run this script from the project directory.")
        sys.exit(1)
    
    launch_app()