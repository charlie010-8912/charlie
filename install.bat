@echo off
chcp 65001 >nul
echo ========================================
echo 麻将手牌识别Demo - 自动安装脚本
echo ========================================
echo.

echo 正在检查Python环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未找到Python，请先安装Python 3.8+
    pause
    exit /b 1
)

echo 正在检查conda环境...
conda --version >nul 2>&1
if errorlevel 1 (
    echo 警告: 未找到conda，将使用pip安装
    set USE_CONDA=0
) else (
    echo 找到conda环境
    set USE_CONDA=1
)

echo.
echo 正在安装依赖包...

if "%USE_CONDA%"=="1" (
    echo 使用conda安装PyTorch...
    conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
    
    echo 使用pip安装其他依赖...
    pip install ultralytics opencv-python pillow pyyaml numpy
) else (
    echo 使用pip安装所有依赖...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    pip install ultralytics opencv-python pillow pyyaml numpy
)

echo.
echo 正在验证安装...
python -c "import torch; print('PyTorch版本:', torch.__version__); print('CUDA可用:', torch.cuda.is_available())"
python -c "import ultralytics; print('Ultralytics版本:', ultralytics.__version__)"

echo.
echo 安装完成！
echo.
echo 使用方法:
echo 1. 运行: python run_demo.py
echo 2. 或直接运行: python mahjong_detector_demo.py
echo.
pause
