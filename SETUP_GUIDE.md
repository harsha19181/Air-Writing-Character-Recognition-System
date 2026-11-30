# Setup Guide for Air Writing and Character Recognition

## Quick Start

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **If you encounter errors with MediaPipe or TensorFlow, install them separately:**
   ```bash
   pip install opencv-python flask numpy pillow pygame
   pip install mediapipe
   pip install tensorflow
   ```

3. **Run the application:**
   ```bash
   python app.py
   ```

4. **Open your web browser and go to:** `http://localhost:5000`

## Features

### Web Interface
- **Home Page:** Main landing page with navigation
- **CAPTCHA Page:** Traditional text-based CAPTCHA verification
- **Feature Page:** Air writing with camera-based character recognition

### Camera-Based Recognition
- **Recognition Modes:**
  - **Alphabets (A-Z):** Uses `bModel.h5` for letter recognition
  - **Numbers (0-9):** Uses `bestmodel.h5` for digit recognition
  - **Off:** Disables recognition for drawing practice

### Hand Gestures (requires MediaPipe)
- **Index finger only:** Draw characters in the air
- **Index + Middle fingers:** Save drawing and attempt recognition
- **Index + Middle + Ring fingers:** Clear the canvas

## Troubleshooting

### MediaPipe Installation Issues
If you encounter proxy or installation issues with MediaPipe:
1. The app will still run with basic functionality
2. Hand tracking will be disabled, but camera feed will work
3. Try installing MediaPipe with: `pip install --user mediapipe`

### TensorFlow Installation Issues
If TensorFlow fails to install:
1. The app will run but character recognition will be disabled
2. You can still draw and use the camera interface
3. Try installing with: `pip install --user tensorflow`

### Camera Issues
If camera doesn't work:
1. Check if other applications are using the camera
2. Try different camera indices (the app tries camera 0, then camera 1)
3. Ensure camera permissions are granted

## Model Files
- **bModel.h5:** Pre-trained model for alphabetic character recognition
- **bestmodel.h5:** Pre-trained model for digit recognition

Both models should be in the root directory of the project.

## Dependencies Explained
- **OpenCV:** Camera capture and image processing
- **Flask:** Web framework for the user interface
- **MediaPipe:** Hand tracking and gesture recognition
- **TensorFlow:** Machine learning models for character recognition
- **NumPy:** Numerical operations
- **Pygame:** Drawing surface for character recognition
- **Pillow:** Image processing utilities