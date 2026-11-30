"""
Digit CNN Model Integration Module
This module integrates the trained digit CNN model with the main application
"""

import os
import numpy as np
import tensorflow as tf
import cv2
import json
from typing import Tuple, Dict, Optional, Union, List
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("DigitIntegration")

class DigitCNNIntegration:
    """Class to integrate the digit CNN model with the main application"""
    
    def __init__(self, 
                model_path: str = None,
                mapping_path: str = None):
        """
        Initialize the integration module
        
        Args:
            model_path: Path to the trained model file
            mapping_path: Path to the class mapping file
        """
        self.model = None
        self.class_mapping = {}
        self.model_loaded = False
        
        # Use default paths if none provided
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, "models")
        
        if model_path is None and os.path.exists(models_dir):
            # Look for models in the models directory
            model_files = [f for f in os.listdir(models_dir) 
                          if f.endswith(".h5") and "digit" in f.lower()]
            if model_files:
                model_path = os.path.join(models_dir, model_files[-1])
                logger.info(f"Using default model: {model_path}")
        
        if mapping_path is None and os.path.exists(models_dir):
            # Look for mapping files in the models directory
            mapping_files = [f for f in os.listdir(models_dir) 
                            if f.endswith(".json") and "digit" in f.lower() and "mapping" in f.lower()]
            if mapping_files:
                mapping_path = os.path.join(models_dir, mapping_files[-1])
                logger.info(f"Using default mapping: {mapping_path}")
        
        # Try to load the model and mapping
        if model_path and os.path.exists(model_path):
            self.load_model(model_path, mapping_path)
    
    def load_model(self, model_path: str, mapping_path: str = None) -> bool:
        """
        Load the trained model and class mapping
        
        Args:
            model_path: Path to the trained model file
            mapping_path: Path to the class mapping file
            
        Returns:
            bool: True if loading was successful, False otherwise
        """
        try:
            logger.info(f"Loading digit CNN model from {model_path}...")
            self.model = tf.keras.models.load_model(model_path)
            logger.info("Model loaded successfully!")
            
            # Load class mapping if available
            if mapping_path and os.path.exists(mapping_path):
                with open(mapping_path, 'r') as f:
                    self.class_mapping = json.load(f)
                logger.info(f"Class mapping loaded with {len(self.class_mapping)} classes")
            else:
                # Create default mapping for 10 classes (0-9)
                logger.info("Creating default class mapping for 10 classes")
                for i in range(10):
                    self.class_mapping[str(i)] = str(i)
            
            self.model_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"Error loading digit CNN model: {e}")
            self.model_loaded = False
            return False
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess an image for prediction
        
        Args:
            image: Input image (grayscale or BGR)
            
        Returns:
            np.ndarray: Processed image ready for model input
        """
        if image is None:
            return None
            
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # Resize to 28x28
        resized = cv2.resize(gray, (28, 28))
        
        # Check if inversion is needed
        mean_pixel = np.mean(resized)
        if mean_pixel > 128:  # If background is light (our drawing is dark)
            resized = 255 - resized  # Invert
            
        # Normalize pixel values
        normalized = resized.astype('float32') / 255.0
        
        # Expand dimensions for model input
        expanded = np.expand_dims(normalized, axis=-1)  # Add channel dimension
        expanded = np.expand_dims(expanded, axis=0)  # Add batch dimension
        
        return expanded
    
    def predict_digit(self, image: np.ndarray) -> Tuple[str, float, Dict]:
        """
        Predict digit from the image
        
        Args:
            image: Input image (grayscale or BGR)
            
        Returns:
            Tuple containing:
                - Predicted digit
                - Confidence score
                - Dictionary with additional prediction info
        """
        if not self.model_loaded or self.model is None:
            return None, 0.0, {"error": "Model not loaded"}
            
        # Preprocess image
        processed_img = self.preprocess_image(image)
        
        if processed_img is None:
            return None, 0.0, {"error": "Image preprocessing failed"}
            
        # Get prediction
        predictions = self.model.predict(processed_img)[0]
        
        # Get top predicted class
        top_class = np.argmax(predictions)
        confidence = float(predictions[top_class])
        
        # Get the digit from class mapping
        digit = self.class_mapping.get(str(top_class), '?')
        
        # Get top 3 predictions for detailed info
        top3_indices = np.argsort(predictions)[-3:][::-1]
        top3_predictions = {
            self.class_mapping.get(str(idx), f'Class_{idx}'): float(predictions[idx])
            for idx in top3_indices
        }
        
        # Return prediction info
        result = {
            "top3": top3_predictions,
            "class_index": int(top_class),
            "prediction_array": [float(x) for x in predictions]
        }
        
        return digit, confidence, result
    
    def is_loaded(self) -> bool:
        """
        Check if the model is loaded
        
        Returns:
            bool: True if model is loaded, False otherwise
        """
        return self.model_loaded
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model
        
        Returns:
            Dict: Model information
        """
        if not self.model_loaded:
            return {"status": "Not loaded"}
            
        # Get model information
        info = {
            "status": "Loaded",
            "num_classes": len(self.class_mapping),
            "input_shape": self.model.input_shape,
            "output_shape": self.model.output_shape,
            "class_mapping": self.class_mapping,
        }
        
        return info
    
    def load_tflite_model(self, model_path: str) -> bool:
        """
        Load a TFLite model for faster inference
        
        Args:
            model_path: Path to the TFLite model file
            
        Returns:
            bool: True if loading was successful, False otherwise
        """
        try:
            # Load TFLite model
            interpreter = tf.lite.Interpreter(model_path=model_path)
            interpreter.allocate_tensors()
            
            # Get input and output tensors
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            # Store interpreter and details
            self.tflite_interpreter = interpreter
            self.tflite_input_details = input_details
            self.tflite_output_details = output_details
            
            logger.info(f"TFLite model loaded successfully from {model_path}")
            logger.info(f"Input shape: {input_details[0]['shape']}")
            logger.info(f"Output shape: {output_details[0]['shape']}")
            
            self.tflite_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"Error loading TFLite model: {e}")
            self.tflite_loaded = False
            return False
    
    def predict_digit_tflite(self, image: np.ndarray) -> Tuple[str, float, Dict]:
        """
        Predict digit from the image using TFLite model
        
        Args:
            image: Input image (grayscale or BGR)
            
        Returns:
            Tuple containing:
                - Predicted digit
                - Confidence score
                - Dictionary with additional prediction info
        """
        if not hasattr(self, 'tflite_loaded') or not self.tflite_loaded:
            return None, 0.0, {"error": "TFLite model not loaded"}
        
        # Preprocess image
        processed_img = self.preprocess_image(image)
        
        if processed_img is None:
            return None, 0.0, {"error": "Image preprocessing failed"}
        
        # Set the tensor to point to the input data to be inferred
        self.tflite_interpreter.set_tensor(
            self.tflite_input_details[0]['index'], 
            processed_img
        )
        
        # Run the inference
        self.tflite_interpreter.invoke()
        
        # Get the output
        predictions = self.tflite_interpreter.get_tensor(
            self.tflite_output_details[0]['index']
        )[0]
        
        # Get top predicted class
        top_class = np.argmax(predictions)
        confidence = float(predictions[top_class])
        
        # Get the digit from class mapping
        digit = self.class_mapping.get(str(top_class), '?')
        
        # Get top 3 predictions for detailed info
        top3_indices = np.argsort(predictions)[-3:][::-1]
        top3_predictions = {
            self.class_mapping.get(str(idx), f'Class_{idx}'): float(predictions[idx])
            for idx in top3_indices
        }
        
        # Return prediction info
        result = {
            "top3": top3_predictions,
            "class_index": int(top_class),
            "prediction_array": [float(x) for x in predictions]
        }
        
        return digit, confidence, result

# Singleton instance for easy access
_digit_cnn = None

def get_digit_cnn(model_path: str = None, mapping_path: str = None) -> DigitCNNIntegration:
    """
    Get the digit CNN integration instance
    
    Args:
        model_path: Path to the trained model file (optional)
        mapping_path: Path to the class mapping file (optional)
        
    Returns:
        DigitCNNIntegration: Instance of the integration class
    """
    global _digit_cnn
    
    if _digit_cnn is None:
        _digit_cnn = DigitCNNIntegration(model_path, mapping_path)
    
    return _digit_cnn

def predict_digit(image: np.ndarray) -> Tuple[str, float, Dict]:
    """
    Predict digit from an image
    
    Args:
        image: Input image (grayscale or BGR)
        
    Returns:
        Tuple containing:
            - Predicted digit
            - Confidence score
            - Dictionary with additional prediction info
    """
    cnn = get_digit_cnn()
    
    if not cnn.is_loaded():
        logger.warning("Digit CNN model not loaded. Trying to load default model...")
        if not cnn.is_loaded():
            return None, 0.0, {"error": "Failed to load model"}
    
    return cnn.predict_digit(image)

if __name__ == "__main__":
    # Simple test to verify integration
    integration = DigitCNNIntegration()
    logger.info(f"Model loaded: {integration.is_loaded()}")
    logger.info(f"Model info: {integration.get_model_info()}")
    
    # Test with a sample image if available
    test_image_path = "test_sample.jpg"
    if os.path.exists(test_image_path):
        img = cv2.imread(test_image_path)
        digit, confidence, info = integration.predict_digit(img)
        logger.info(f"Predicted digit: {digit}")
        logger.info(f"Confidence: {confidence}")
        logger.info(f"Top 3 predictions: {info.get('top3', {})}")
    else:
        logger.info(f"Test image not found: {test_image_path}")
        logger.info("To test: create an image file named 'test_sample.jpg' with a written digit")