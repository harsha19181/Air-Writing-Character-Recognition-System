@echo off
echo Digit CNN Trainer for Numbers (0-9)
echo ====================================

rem Check for Python installation
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python 3.7+ and try again
    pause
    exit /b
)

rem Check for required packages
echo Checking required packages...
python -c "import sys; print('Python', sys.version)" 
echo Installing required packages if needed...
python -m pip install --upgrade pip
python -m pip install tensorflow numpy matplotlib opencv-python pandas seaborn scikit-learn

rem Create models directory if it doesn't exist
if not exist models mkdir models

rem Ask user what datasets to use
echo.
echo Available datasets for training:
echo 1. MNIST only (faster training)
echo 2. MNIST with augmentation (better accuracy)
echo 3. MNIST + USPS + Augmentation (best accuracy but slower training)
echo 4. All datasets (MNIST + USPS + SVHN + Augmentation - most comprehensive)
echo.

set /p DATASET_CHOICE="Choose datasets to use (1-4, default=2): "

if "%DATASET_CHOICE%"=="1" (
    set DATASETS=mnist
) else if "%DATASET_CHOICE%"=="3" (
    set DATASETS=mnist usps mnist_augmented
) else if "%DATASET_CHOICE%"=="4" (
    set DATASETS=mnist usps svhn mnist_augmented
) else (
    rem Default to option 2
    set DATASETS=mnist mnist_augmented
)

rem Ask user what model architecture to use
echo.
echo Choose model architecture:
echo 1. Simple (fastest, smaller model)
echo 2. Advanced (better accuracy, recommended)
echo 3. ResNet (best accuracy but slowest training)
echo.

set /p ARCH_CHOICE="Choose architecture (1-3, default=2): "

if "%ARCH_CHOICE%"=="1" (
    set ARCHITECTURE=simple
) else if "%ARCH_CHOICE%"=="3" (
    set ARCHITECTURE=resnet
) else (
    rem Default to option 2
    set ARCHITECTURE=advanced
)

rem Ask user for training epochs
echo.
set /p EPOCHS="Number of training epochs (default=30): "

if "%EPOCHS%"=="" set EPOCHS=30

rem Start training
echo.
echo Starting CNN training for digit recognition (0-9)...
echo Datasets: %DATASETS%
echo Architecture: %ARCHITECTURE%
echo Epochs: %EPOCHS%
echo.
echo Training will use data augmentation and save the best model.
echo This may take a while depending on your hardware.
echo.

python digit_cnn_trainer.py --datasets %DATASETS% --architecture %ARCHITECTURE% --epochs %EPOCHS%

echo.
echo Training completed!
echo.
echo You can test the model using:
echo   python test_digit_model.py
echo.
echo Or with a custom image:
echo   python test_digit_model.py --image path/to/image.jpg
echo.
echo Or with your webcam:
echo   python test_digit_model.py --camera
echo.

pause