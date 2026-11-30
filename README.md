<div align="center">

# ✋ Air-Writing Character Recognition System

**Real-time hand-gesture digit recognition in the air powered by MediaPipe, OpenCV, and a 10-model CNN Ensemble, integrated with an interactive handwritten-style CAPTCHA verification web app.**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.7-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![Flask](https://img.shields.io/badge/Flask-2.1-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)

[Features](#-key-features) • [Architecture](#-system-architecture) • [Quick Start](#-quick-start) • [Gestures](#-hand-gestures-guide) • [Project Structure](#-project-structure)

</div>

---

## 📖 Overview

**Air-Writing Character Recognition System** bridges computer vision and deep learning to enable touchless digit input via a standard webcam. Using **MediaPipe Hands** for 21-landmark real-time hand tracking, users draw digits (`0–9`) in mid-air with their index finger. Strokes are captured onto a virtual canvas, preprocessed, and classified by a **10-model CNN Ensemble** trained on augmented MNIST data—with dedicated geometric disambiguation for commonly confused digit pairs (`1/7`, `3/8`, `6/9`, `0/6`, `1/2`).

Recognized digits are streamed directly into a **Flask web interface** where users can solve dynamically generated 6-digit numeric CAPTCHAs hands-free.

---

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| **Real-Time Hand Tracking** | 21-landmark detection via MediaPipe Hands with skin-color fallback detection |
| **10-Model CNN Ensemble** | Majority-voting ensemble (`models/ensemble_model_0..9.h5`) trained with rotation, zoom, shift & shear augmentation |
| **Smart Disambiguation** | Post-processing heuristics in `digit_classifier_utils.py` to resolve ambiguous pairs (`0/6`, `1/2`, `1/7`, `3/8`, `6/9`) |
| **Gesture-Controlled Canvas** | Switch between Draw, Save/Predict, Clear, and Erase modes using finger gestures or on-screen icons |
| **Dynamic Numeric CAPTCHA** | Generates 6-digit anti-confusion CAPTCHAs (`captcha.py`) with auto-fill from air-written predictions |
| **Live Web Streaming** | MJPEG video feed and async status polling served via Flask (`app.py`) |

---

## 🏗 System Architecture

```mermaid
flowchart LR
    A["Webcam Feed (OpenCV)"] --> B["Hand Tracking (MediaPipe)"]
    B --> C["Virtual Canvas & Gesture State"]
    C -->|"Save / Predict Gesture"| D["Preprocessing (28x28 Grayscale)"]
    D --> E["10-Model CNN Ensemble"]
    E --> F["Geometric Disambiguation"]
    F --> G["Flask API & UI Auto-Fill"]
    G --> H["CAPTCHA Verification"]
```

---

## 🛠 Tech Stack

- **Backend & Web**: Flask, Jinja2, HTML5, CSS3, Vanilla JS
- **Computer Vision**: OpenCV (`opencv-contrib-python`), MediaPipe Hands, Pillow
- **Deep Learning**: TensorFlow / Keras (10-model Conv2D + BatchNorm + Dropout ensemble)
- **Utilities**: NumPy, Pygame, scikit-learn, Matplotlib

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/harsha19181/Air-Writing-Character-Recognition-System.git
cd Air-Writing-Character-Recognition-System
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Application

```bash
python app.py
```

Open your browser and navigate to **`http://127.0.0.1:5000`**.

> [!TIP]
> To retrain the 10-model CNN ensemble from scratch on MNIST, run:
> ```bash
> python train_ensemble.py
> ```

---

## 🖐 Hand Gestures Guide

| Gesture | Action |
| :--- | :--- |
| **Index Finger Up** | Draw strokes in the air on the virtual canvas |
| **Index + Middle Fingers Up** | Capture drawing and run ensemble digit prediction |
| **Index + Middle + Ring Fingers Up** | Clear the canvas |
| **Hover over Eraser / Marker Icon** | Toggle between erase and draw modes |

---

## 📁 Project Structure

```text
Air-Writing-Character-Recognition-System/
├── app.py                        # Flask server & CAPTCHA/video routes
├── VirtualPainter.py             # Core CV pipeline, gesture logic & ensemble inference
├── HandTrackingModule.py         # MediaPipe hand landmark detector wrapper
├── captcha.py                    # Dynamic 6-digit numeric CAPTCHA generator
├── digit_classifier_utils.py     # Geometric post-processing & digit disambiguation
├── train_ensemble.py             # Training script for the 10-model MNIST CNN ensemble
├── improved_mnist_model.h5       # Standalone MNIST CNN checkpoint
├── num_labels.json               # Class index-to-digit mapping
├── requirements.txt              # Python dependencies
├── SETUP_GUIDE.md                # Additional setup & troubleshooting notes
├── models/                       # Pre-trained ensemble_model_0.h5 .. ensemble_model_9.h5
├── numbers/                      # Standalone digit CNN training & evaluation utilities
├── static/                       # CSS, JS, and UI icon assets (marker, eraser)
└── templates/                    # Flask HTML templates (feature, captcha, contact)
```

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
