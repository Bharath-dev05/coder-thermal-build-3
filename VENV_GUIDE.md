# Virtual Environment Setup Guide

## 🐍 Python Virtual Environment (venv) Guide

### What is a Virtual Environment?
A virtual environment is an isolated Python environment that allows you to install packages without affecting your system Python installation. This is essential for managing project dependencies.

## 📋 Quick Reference Commands

### Windows (PowerShell/CMD)
```bash
# Create virtual environment
python -m venv thermal_env

# Activate virtual environment
thermal_env\Scripts\activate

# Deactivate virtual environment
deactivate

# Check if venv is active (should show venv path)
python -c "import sys; print(sys.executable)"
```

### Linux/Mac (Bash/Zsh)
```bash
# Create virtual environment
python3 -m venv thermal_env

# Activate virtual environment
source thermal_env/bin/activate

# Deactivate virtual environment
deactivate
```

## 🚀 Step-by-Step Setup for This Project

### 1. Create Virtual Environment (if not exists)
```bash
# Navigate to project directory
cd c:\Users\DELL\OneDrive\Desktop\Qoder_thermla

# Create virtual environment
python -m venv thermal_env
```

### 2. Activate Virtual Environment
```bash
# Windows
thermal_env\Scripts\activate

# You should see (thermal_env) in your prompt
```

### 3. Install Project Dependencies
```bash
# Install all required packages
pip install -r requirements.txt

# Or install individual packages
pip install torch torchvision
pip install streamlit
pip install opencv-python
pip install matplotlib
pip install numpy
```

### 4. Verify Installation
```bash
# Check installed packages
pip list

# Test import of key packages
python -c "import torch; import streamlit; print('All packages installed successfully!')"
```

## 📁 Project Structure with Virtual Environment

```
Qoder_thermla/
├── thermal_env/              # Virtual environment (don't commit to git)
│   ├── Scripts/              # Windows executables
│   ├── Lib/                  # Python packages
│   └── Include/              # Header files
├── models/                   # Your model code
├── utils/                    # Utilities
├── app.py                    # Streamlit app
├── requirements.txt          # Dependencies list
└── .gitignore               # Exclude thermal_env from git
```

## 🔧 Managing Dependencies

### Export Current Environment
```bash
# Generate requirements.txt from current environment
pip freeze > requirements.txt
```

### Install from Requirements
```bash
# Install all packages from requirements.txt
pip install -r requirements.txt
```

### Update Packages
```bash
# Update a specific package
pip install --upgrade torch

# Update all packages
pip list --outdated
pip install --upgrade package_name
```

## 💡 Best Practices

### 1. Always Use Virtual Environment
- Never install packages globally for projects
- Each project should have its own virtual environment
- Keeps dependencies isolated and manageable

### 2. Use Requirements File
- Always maintain an updated `requirements.txt`
- Pin versions for production: `torch==2.0.0`
- Use ranges for development: `torch>=2.0.0`

### 3. Don't Commit Virtual Environment
Add to `.gitignore`:
```
thermal_env/
.venv/
venv/
env/
__pycache__/
*.pyc
```

### 4. Environment Variables
Create a `.env` file for environment-specific settings:
```
CUDA_VISIBLE_DEVICES=0
MODEL_PATH=./outputs/checkpoints/best.pth
```

## 🐍 IDE Integration

### VS Code
1. Open Command Palette (Ctrl+Shift+P)
2. Type "Python: Select Interpreter"
3. Choose `thermal_env\Scripts\python.exe`

### PyCharm
1. File → Settings → Project → Python Interpreter
2. Add → Existing Environment
3. Select `thermal_env\Scripts\python.exe`

## 🚨 Troubleshooting

### Common Issues

#### 1. "python is not recognized"
```bash
# Use full path
C:\Python39\python.exe -m venv thermal_env
```

#### 2. Activation script not found
```bash
# Check if Scripts directory exists
dir thermal_env\Scripts\

# Try different activation method
python thermal_env\Scripts\activate.py
```

#### 3. Permission errors on Windows
```bash
# Run PowerShell as Administrator or enable execution policy
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

#### 4. Package installation fails
```bash
# Update pip first
python -m pip install --upgrade pip

# Use --user flag if needed
pip install --user package_name
```

### Verify Virtual Environment is Working
```bash
# Should show virtual environment path
where python
python -c "import sys; print(sys.prefix)"

# Should show (thermal_env) in prompt
echo $PS1  # Linux/Mac
echo %PROMPT%  # Windows
```

## 🔄 Switching Between Environments

### Multiple Projects
```bash
# Project 1
cd project1
source venv1/bin/activate
pip install -r requirements.txt

# Switch to Project 2
deactivate
cd ../project2
source venv2/bin/activate
pip install -r requirements.txt
```

## 📋 Useful Commands

```bash
# Show current Python path
which python  # Linux/Mac
where python  # Windows

# Show installed packages
pip list

# Show package info
pip show torch

# Uninstall package
pip uninstall package_name

# Clean install (if corrupted)
rm -rf thermal_env  # Linux/Mac
rmdir /s thermal_env  # Windows
python -m venv thermal_env
```

## 🎯 Quick Setup for New Team Members

```bash
# 1. Clone repository
git clone <repository_url>
cd Qoder_thermla

# 2. Create and activate virtual environment
python -m venv thermal_env
thermal_env\Scripts\activate  # Windows
source thermal_env/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Test installation
python create_samples.py
streamlit run app.py
```

## ✅ Environment Status Check

Use this command to verify everything is working:

```bash
python -c "
import sys
import torch
import streamlit
print('✅ Python:', sys.executable)
print('✅ Virtual Environment:', 'thermal_env' in sys.executable)
print('✅ PyTorch version:', torch.__version__)
print('✅ Streamlit version:', streamlit.__version__)
print('✅ CUDA available:', torch.cuda.is_available())
print('🎉 Environment is ready!')
"
```