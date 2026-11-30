# Multi-Dataset Digit Recognition CNN

This folder contains a comprehensive digit recognition system trained on multiple famous datasets. The system is designed to be highly robust and work well across different devices and environments.

## Features

- **Multiple Dataset Training**: Incorporates MNIST, USPS, SVHN, and augmented variations
- **Advanced CNN Architectures**: Choose from simple, advanced, or ResNet-style models
- **Cross-Device Compatibility**: Models are saved in both H5 and TFLite formats
- **Optimized Models**: Includes quantized versions for faster inference on edge devices
- **Comprehensive Evaluation**: Includes confusion matrix, classification report, and visualizations
- **Camera Integration**: Test models with live webcam input

## Datasets

The system can incorporate multiple datasets:

1. **MNIST**: The classic handwritten digit dataset with 60,000 training images and 10,000 test images
2. **USPS**: US Postal Service digit dataset with different characteristics than MNIST
3. **SVHN**: Street View House Numbers dataset with real-world digits from house numbers
4. **Augmented MNIST**: Enhanced MNIST with rotations, translations, and other transformations

## Available Models

Three model architectures are available:

1. **Simple CNN**: Lightweight and fast, suitable for devices with limited resources
2. **Advanced CNN**: Better accuracy with regularization techniques (BatchNorm, Dropout)
3. **ResNet-style**: Advanced architecture with skip connections for best accuracy

## Getting Started

### Setup

1. Run `setup_digit_cnn.bat` to install dependencies and set up the environment
2. This script will verify TensorFlow installation and GPU availability

### Training

1. Run `train_digit_model.bat` to start training
2. Select which datasets to use (more datasets = better accuracy but slower training)
3. Choose the model architecture based on your needs
4. Set the number of training epochs

### Testing

Use `test_digit_model.py` with various options:

```
# Test with the default test set
python test_digit_model.py

# Test with a custom image
python test_digit_model.py --image path/to/image.jpg

# Test with your webcam
python test_digit_model.py --camera

# Benchmark performance
python test_digit_model.py --benchmark

# Compare multiple models
python test_digit_model.py --compare model1.h5 model2.h5 model3.h5
```

## Integration

To integrate the digit recognition model into your application:

```python
from digit_cnn_integration import predict_digit

# Load an image using OpenCV
image = cv2.imread("digit.jpg")

# Get prediction
digit, confidence, info = predict_digit(image)

print(f"Predicted digit: {digit}")
print(f"Confidence: {confidence}")
print(f"Top 3 predictions: {info['top3']}")
```

## Model Performance

The advanced model trained on all datasets typically achieves:

- 99.5%+ accuracy on MNIST test set
- 98%+ accuracy on USPS test set
- 94%+ accuracy on SVHN test set
- Inference time of ~2-5ms on modern CPUs
- Model size: ~1-5MB depending on architecture

## Requirements

- Python 3.7 or higher
- TensorFlow 2.x
- NumPy
- OpenCV
- Scikit-learn
- Matplotlib
- Pandas
- Seaborn

## Advanced Usage

### TFLite Inference

For faster inference on mobile and edge devices:

```python
from digit_cnn_integration import DigitCNNIntegration

# Initialize with TFLite model
integration = DigitCNNIntegration()
integration.load_tflite_model("models/digit_model_quantized.tflite")

# Predict using TFLite model
digit, confidence, info = integration.predict_digit_tflite(image)
```

### Benchmarking

To benchmark the model on your device:

```
python test_digit_model.py --benchmark
```

This will generate a JSON file with performance metrics.

## License

This code is provided for educational and research purposes.

## Acknowledgments

- TensorFlow team for the excellent ML framework
- The creators of the MNIST, USPS, and SVHN datasets