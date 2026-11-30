@echo off
echo Digit CNN Model Setup
echo ===================
echo This script will set up the environment for training and using the Digit CNN model.

rem Check for Python installation
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python 3.7+ and try again
    pause
    exit /b
)

echo Python detected. Installing required packages...

rem Install required packages
python -m pip install --upgrade pip
python -m pip install tensorflow numpy matplotlib opencv-python scikit-learn pandas seaborn pillow tensorflow-datasets

rem Create required directories
echo Creating required directories...
if not exist models mkdir models
if not exist data mkdir data

rem Check TensorFlow GPU support
echo Checking TensorFlow GPU support...
python -c "import tensorflow as tf; print('GPU Available: ', len(tf.config.list_physical_devices('GPU'))>0); print('TensorFlow version: ', tf.__version__)"

echo Setup completed successfully!
echo.
echo Available scripts:
echo   * train_digit_model.bat - Train the digit CNN model
echo   * test_digit_model.py - Test the trained model
echo   * digit_cnn_integration.py - Integration module for the main application
echo.
echo Example usage:
echo   1. Run train_digit_model.bat to train the model
echo   2. Use test_digit_model.py to test the trained model
echo   3. Integrate with the main application using digit_cnn_integration.py
echo.

pause