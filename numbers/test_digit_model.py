"""
Digit CNN Model Test Script
This script tests the trained CNN model on sample data and provides evaluation metrics
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import json
from digit_cnn_trainer import DigitCNNTrainer
import argparse
import random
import time
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("digit_test.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("DigitTester")

def test_model(model_path, mapping_path=None, test_sample_count=25):
    """
    Test a trained digit recognition model
    
    Args:
        model_path: Path to the saved model file
        mapping_path: Path to the class mapping file (optional)
        test_sample_count: Number of test samples to display
    """
    # Create trainer instance and load model
    trainer = DigitCNNTrainer()
    success = trainer.load_model(model_path, mapping_path)
    
    if not success:
        logger.error("Failed to load model. Exiting.")
        return
    
    # Load test data
    logger.info("Loading MNIST dataset for testing...")
    trainer.download_mnist()
    
    # Get test data
    x_test = trainer.datasets['mnist']['x_test']
    y_test = trainer.datasets['mnist']['y_test']
    
    # Reshape for CNN input (add channel dimension)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    # Convert to categorical
    y_test_cat = tf.keras.utils.to_categorical(y_test, 10)
    
    # Evaluate model
    logger.info("Evaluating model...")
    loss, accuracy = trainer.model.evaluate(x_test, y_test_cat, verbose=1)
    logger.info(f"Test accuracy: {accuracy:.4f}")
    logger.info(f"Test loss: {loss:.4f}")
    
    # Get predictions
    y_pred = trainer.model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Show classification report
    class_names = [str(i) for i in range(10)]
    report = classification_report(y_test, y_pred_classes, target_names=class_names)
    logger.info("\nClassification Report:")
    logger.info(f"\n{report}")
    
    # Display random test samples with predictions
    indices = random.sample(range(len(x_test)), min(test_sample_count, len(x_test)))
    
    plt.figure(figsize=(15, 12))
    for i, idx in enumerate(indices):
        plt.subplot(5, 5, i+1)
        img = x_test[idx].reshape(28, 28)
        plt.imshow(img, cmap='gray')
        
        true_digit = y_test[idx]
        pred_digit = y_pred_classes[idx]
        confidence = float(y_pred[idx][pred_digit])
        
        title_color = 'green' if true_digit == pred_digit else 'red'
        plt.title(f"True: {true_digit}\nPred: {pred_digit} ({confidence:.2f})", 
                  color=title_color, fontsize=10)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig("digit_test_results.png")
    plt.close()
    
    logger.info(f"\nTest results saved as 'digit_test_results.png'")

def test_custom_image(model_path, image_path, mapping_path=None):
    """
    Test the model on a custom image file
    
    Args:
        model_path: Path to the saved model file
        image_path: Path to the image file to test
        mapping_path: Path to the class mapping file (optional)
    """
    # Create trainer instance and load model
    trainer = DigitCNNTrainer()
    success = trainer.load_model(model_path, mapping_path)
    
    if not success:
        logger.error("Failed to load model. Exiting.")
        return
    
    # Test the image
    digit, confidence = trainer.predict_digit(image_path=image_path)
    
    # Display results
    if digit is not None:
        logger.info(f"Predicted digit: {digit}")
        logger.info(f"Confidence: {confidence:.4f}")
        
        # Display the image with prediction
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        plt.figure(figsize=(6, 6))
        plt.imshow(image, cmap='gray')
        plt.title(f"Predicted: {digit} (Confidence: {confidence:.4f})")
        plt.axis('off')
        plt.savefig("digit_custom_prediction.png")
        plt.close()
        
        logger.info(f"Prediction image saved as 'digit_custom_prediction.png'")
    else:
        logger.error("Failed to make a prediction.")

def benchmark_performance(model_path, mapping_path=None, num_iterations=1000):
    """
    Benchmark the model's inference performance
    
    Args:
        model_path: Path to the saved model file
        mapping_path: Path to the class mapping file (optional)
        num_iterations: Number of iterations for benchmarking
    """
    # Create trainer instance and load model
    trainer = DigitCNNTrainer()
    success = trainer.load_model(model_path, mapping_path)
    
    if not success:
        logger.error("Failed to load model. Exiting.")
        return
    
    # Create random test images
    test_images = np.random.rand(num_iterations, 28, 28, 1).astype(np.float32)
    
    # Warmup
    logger.info("Warming up model...")
    _ = trainer.model.predict(test_images[:10])
    
    # Benchmark
    logger.info(f"Benchmarking model with {num_iterations} iterations...")
    start_time = time.time()
    
    predictions = trainer.model.predict(test_images)
    
    end_time = time.time()
    duration = end_time - start_time
    
    # Calculate statistics
    avg_time_per_image = duration / num_iterations * 1000  # milliseconds
    fps = num_iterations / duration
    
    logger.info(f"Benchmark results:")
    logger.info(f"Total time: {duration:.2f} seconds")
    logger.info(f"Average inference time: {avg_time_per_image:.2f} ms per image")
    logger.info(f"Throughput: {fps:.2f} images per second")
    
    # Get model info
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    logger.info(f"Model size: {model_size_mb:.2f} MB")
    
    # Save benchmark results
    benchmark_results = {
        "model_path": model_path,
        "num_iterations": num_iterations,
        "total_time_seconds": float(duration),
        "avg_time_ms": float(avg_time_per_image),
        "throughput_fps": float(fps),
        "model_size_mb": float(model_size_mb),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open("digit_benchmark_results.json", "w") as f:
        json.dump(benchmark_results, f, indent=4)
    
    logger.info(f"Benchmark results saved to 'digit_benchmark_results.json'")

def test_camera():
    """
    Test the model with a live camera feed
    """
    # Create trainer instance
    trainer = DigitCNNTrainer()
    
    # Find available models
    models_dir = os.path.join(".", "models")
    model_files = [f for f in os.listdir(models_dir) if f.endswith(".h5") and "digit" in f.lower()]
    
    if not model_files:
        logger.error("No digit models found. Please train a model first.")
        return
    
    # Use the most recent model
    model_path = os.path.join(models_dir, model_files[-1])
    mapping_path = os.path.join(models_dir, "digit_class_mapping.json")
    
    logger.info(f"Using model: {model_path}")
    success = trainer.load_model(model_path, mapping_path)
    
    if not success:
        logger.error("Failed to load model. Exiting.")
        return
    
    # Initialize webcam
    logger.info("Starting camera feed. Press 'q' to quit, 'c' to capture.")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        logger.error("Error: Could not open camera.")
        return
    
    while True:
        # Read frame
        ret, frame = cap.read()
        
        if not ret:
            logger.error("Error: Failed to capture frame.")
            break
        
        # Create a region of interest rectangle
        height, width, _ = frame.shape
        roi_size = min(width, height) // 2
        x1 = (width - roi_size) // 2
        y1 = (height - roi_size) // 2
        x2 = x1 + roi_size
        y2 = y1 + roi_size
        
        # Draw ROI rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Add instruction text
        cv2.putText(frame, "Press 'c' to capture, 'q' to quit", 
                   (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display the frame
        cv2.imshow("Digit Recognition", frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        # If 'q' is pressed, quit
        if key == ord('q'):
            break
            
        # If 'c' is pressed, capture and recognize
        elif key == ord('c'):
            # Extract ROI
            roi = frame[y1:y2, x1:x2]
            
            # Convert to grayscale
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # Make prediction
            digit, confidence = trainer.predict_digit(image=gray)
            
            if digit is not None:
                logger.info(f"Predicted digit: {digit}")
                logger.info(f"Confidence: {confidence:.4f}")
                
                # Display the ROI with prediction
                pred_image = cv2.resize(gray, (200, 200))
                cv2.putText(pred_image, f"Pred: {digit}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(pred_image, f"Conf: {confidence:.2f}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow("Prediction", pred_image)
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

def compare_models(model_paths, test_size=1000):
    """
    Compare multiple models on the same test data
    
    Args:
        model_paths: List of model paths to compare
        test_size: Number of test samples to use
    """
    if len(model_paths) < 2:
        logger.error("Need at least 2 models to compare.")
        return
    
    # Create trainer instance
    trainer = DigitCNNTrainer()
    
    # Load test data
    logger.info("Loading MNIST dataset for testing...")
    trainer.download_mnist()
    
    # Get test data
    x_test = trainer.datasets['mnist']['x_test']
    y_test = trainer.datasets['mnist']['y_test']
    
    # Limit test size if needed
    if test_size < len(x_test):
        indices = np.random.choice(len(x_test), test_size, replace=False)
        x_test = x_test[indices]
        y_test = y_test[indices]
    
    # Reshape for CNN input (add channel dimension)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    # Convert to categorical
    y_test_cat = tf.keras.utils.to_categorical(y_test, 10)
    
    # Compare each model
    results = {}
    
    for model_path in model_paths:
        model_name = os.path.basename(model_path)
        
        # Load model
        logger.info(f"Testing model: {model_name}")
        success = trainer.load_model(model_path)
        
        if not success:
            logger.error(f"Failed to load model: {model_path}. Skipping.")
            continue
        
        # Evaluate model
        start_time = time.time()
        loss, accuracy = trainer.model.evaluate(x_test, y_test_cat, verbose=1)
        eval_time = time.time() - start_time
        
        # Get predictions
        start_time = time.time()
        y_pred = trainer.model.predict(x_test)
        infer_time = time.time() - start_time
        
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Calculate metrics
        confusion_mat = confusion_matrix(y_test, y_pred_classes)
        avg_infer_time = infer_time / len(x_test) * 1000  # ms
        
        # Store results
        results[model_name] = {
            'accuracy': float(accuracy),
            'loss': float(loss),
            'eval_time': float(eval_time),
            'avg_inference_time_ms': float(avg_infer_time),
            'model_size_mb': os.path.getsize(model_path) / (1024 * 1024)
        }
        
        logger.info(f"Model: {model_name}")
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Avg. inference time: {avg_infer_time:.2f} ms")
        logger.info(f"Model size: {results[model_name]['model_size_mb']:.2f} MB")
        logger.info("-------------------------")
    
    # Save comparison results
    with open("model_comparison.json", "w") as f:
        json.dump(results, f, indent=4)
    
    logger.info(f"Comparison results saved to 'model_comparison.json'")
    
    # Plot comparison
    plt.figure(figsize=(10, 6))
    
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    infer_times = [results[name]['avg_inference_time_ms'] for name in model_names]
    model_sizes = [results[name]['model_size_mb'] for name in model_names]
    
    width = 0.3
    x = np.arange(len(model_names))
    
    plt.subplot(1, 3, 1)
    plt.bar(x, accuracies, width, color='blue')
    plt.title('Accuracy')
    plt.xticks(x, model_names, rotation=45)
    plt.ylim([min(accuracies) * 0.9, max(accuracies) * 1.1])
    
    plt.subplot(1, 3, 2)
    plt.bar(x, infer_times, width, color='green')
    plt.title('Inference Time (ms)')
    plt.xticks(x, model_names, rotation=45)
    
    plt.subplot(1, 3, 3)
    plt.bar(x, model_sizes, width, color='red')
    plt.title('Model Size (MB)')
    plt.xticks(x, model_names, rotation=45)
    
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    plt.close()
    
    logger.info(f"Comparison chart saved to 'model_comparison.png'")

if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Test digit recognition model")
    parser.add_argument("--model", type=str, default="models/digit_model_final.h5",
                        help="Path to trained model file")
    parser.add_argument("--mapping", type=str, default="models/digit_class_mapping.json",
                        help="Path to class mapping file")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to an image file to test (optional)")
    parser.add_argument("--camera", action="store_true",
                        help="Use camera feed for testing")
    parser.add_argument("--benchmark", action="store_true",
                        help="Benchmark model performance")
    parser.add_argument("--compare", nargs='+', default=None,
                        help="List of model paths to compare")
    
    args = parser.parse_args()
    
    # Run the appropriate test
    if args.compare:
        compare_models(args.compare)
    elif args.camera:
        test_camera()
    elif args.image:
        test_custom_image(args.model, args.image, args.mapping)
    elif args.benchmark:
        benchmark_performance(args.model, args.mapping)
    else:
        test_model(args.model, args.mapping)