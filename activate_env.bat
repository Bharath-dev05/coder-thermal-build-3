@echo off
REM Activate thermal super-resolution virtual environment

echo 🌡️ Activating Thermal Super-Resolution Environment...
echo.

REM Check if virtual environment exists
if not exist "thermal_env\Scripts\activate.bat" (
    echo ❌ Virtual environment not found!
    echo Please run: python -m venv thermal_env
    echo Then run: thermal_env\Scripts\activate
    pause
    exit /b 1
)

REM Activate virtual environment
call thermal_env\Scripts\activate.bat

echo ✅ Virtual environment activated!
echo 📍 Current Python: 
python -c "import sys; print(sys.executable)"
echo.

REM Check key packages
echo 🔍 Checking installed packages...
python -c "
try:
    import torch
    import streamlit
    print('✅ PyTorch:', torch.__version__)
    print('✅ Streamlit:', streamlit.__version__)
    print('✅ CUDA available:', torch.cuda.is_available())
    print()
    print('🎉 Environment ready!')
    print('📝 To launch the web app, run: streamlit run app.py')
    print('📝 To deactivate, run: deactivate')
except ImportError as e:
    print('❌ Missing packages:', e)
    print('📝 Install with: pip install -r requirements.txt')
"

echo.
echo 💡 Available commands:
echo    streamlit run app.py        - Launch web interface
echo    python train.py             - Train model
echo    python inference.py         - Run inference
echo    python create_samples.py    - Create test images
echo    deactivate                  - Exit virtual environment