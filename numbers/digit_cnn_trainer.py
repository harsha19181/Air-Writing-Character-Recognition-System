"""
Digit CNN Trainer for numbers (0-9)
This script trains a CNN model on multiple digit datasets (MNIST, USPS, SVHN) to recognize handwritten
and printed digits with robust performance across different devices and applications.
"""

import os
import numpy as np
import tensorflow as tf
import json
import matplotlib.pyplot as plt
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, concatenate
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import datetime
import requests
import tarfile
import zipfile
import gzip
import struct
import io
import time
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("digit_trainer.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("DigitTrainer")

# Make sure TensorFlow is using GPU if available
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logger.info(f"GPUs found: {len(gpus)}")
    except RuntimeError as e:
        logger.error(f"GPU error: {e}")
else:
    logger.info("No GPUs found, using CPU")

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class DigitCNNTrainer:
    """
    Class for training a CNN model for digit recognition (0-9)
    using multiple datasets for improved robustness
    """
    
    def __init__(self, base_path="./"):
        """
        Initialize the trainer
        
        Args:
            base_path: Base path for saving models and data
        """
        self.base_path = base_path
        self.models_dir = os.path.join(base_path, "models")
        self.data_dir = os.path.join(base_path, "data")
        
        # Create directories if they don't exist
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Initialize class attributes
        self.model = None
        self.history = None
        self.datasets = {}
        self.class_mapping = {str(i): str(i) for i in range(10)}  # Simple 0-9 mapping
        self.num_classes = 10  # Digits 0-9
        
        # Datasets to load
        self.available_datasets = ['mnist', 'usps', 'svhn', 'mnist_augmented']
        
        # Save the class mapping for later use
        with open(os.path.join(self.models_dir, "digit_class_mapping.json"), "w") as f:
            json.dump(self.class_mapping, f)
    
    def download_mnist(self):
        """
        Download and prepare the MNIST dataset
        """
        logger.info("Downloading MNIST dataset...")
        
        # File paths
        mnist_path = os.path.join(self.data_dir, "mnist")
        os.makedirs(mnist_path, exist_ok=True)
        
        # URLs for MNIST dataset files
        urls = {
            'train_images': 'http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz',
            'train_labels': 'http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz',
            'test_images': 'http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz',
            'test_labels': 'http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz'
        }
        
        # Download and extract files
        file_paths = {}
        for name, url in urls.items():
            gz_path = os.path.join(mnist_path, os.path.basename(url))
            file_paths[name] = gz_path.replace('.gz', '')
            
            # Download if not already present
            if not os.path.exists(file_paths[name]):
                if not os.path.exists(gz_path):
                    logger.info(f"Downloading {url}...")
                    response = requests.get(url)
                    with open(gz_path, 'wb') as f:
                        f.write(response.content)
                
                # Extract
                with gzip.open(gz_path, 'rb') as f_in:
                    with open(file_paths[name], 'wb') as f_out:
                        f_out.write(f_in.read())
        
        # Read MNIST dataset
        with open(file_paths['train_images'], 'rb') as f:
            _, num_train_images, rows, cols = struct.unpack('>IIII', f.read(16))
            train_images = np.frombuffer(f.read(), dtype=np.uint8)
            train_images = train_images.reshape(num_train_images, rows, cols)
        
        with open(file_paths['train_labels'], 'rb') as f:
            _, num_train_labels = struct.unpack('>II', f.read(8))
            train_labels = np.frombuffer(f.read(), dtype=np.uint8)
        
        with open(file_paths['test_images'], 'rb') as f:
            _, num_test_images, rows, cols = struct.unpack('>IIII', f.read(16))
            test_images = np.frombuffer(f.read(), dtype=np.uint8)
            test_images = test_images.reshape(num_test_images, rows, cols)
        
        with open(file_paths['test_labels'], 'rb') as f:
            _, num_test_labels = struct.unpack('>II', f.read(8))
            test_labels = np.frombuffer(f.read(), dtype=np.uint8)
        
        # Normalize and reshape
        train_images = train_images.astype('float32') / 255.0
        test_images = test_images.astype('float32') / 255.0
        
        # Split into training and validation sets
        x_train, x_val, y_train, y_val = train_test_split(
            train_images, train_labels, test_size=0.1, random_state=42
        )
        
        # Store the dataset
        self.datasets['mnist'] = {
            'x_train': x_train,
            'y_train': y_train,
            'x_val': x_val,
            'y_val': y_val,
            'x_test': test_images,
            'y_test': test_labels
        }
        
        logger.info(f"MNIST dataset loaded: {len(x_train)} training, {len(x_val)} validation, {len(test_images)} test samples")
        
    def download_usps(self):
        """
        Download and prepare the USPS dataset
        """
        logger.info("Downloading USPS dataset...")
        
        # File paths
        usps_path = os.path.join(self.data_dir, "usps")
        os.makedirs(usps_path, exist_ok=True)
        
        # URLs for USPS dataset
        url = "https://www.kaggle.com/bistaumanga/usps-dataset/download"
        
        try:
            # Using TensorFlow Datasets as an alternative
            import tensorflow_datasets as tfds
            
            logger.info("Loading USPS dataset from TensorFlow Datasets...")
            usps_dataset = tfds.load("usps", split=['train', 'test'])
            
            train_images = []
            train_labels = []
            test_images = []
            test_labels = []
            
            # Process training data
            for example in tfds.as_numpy(usps_dataset[0]):
                image = example['image']
                label = example['label']
                train_images.append(image)
                train_labels.append(label)
                
            # Process test data
            for example in tfds.as_numpy(usps_dataset[1]):
                image = example['image']
                label = example['label']
                test_images.append(image)
                test_labels.append(label)
                
            train_images = np.array(train_images).astype('float32') / 255.0
            train_labels = np.array(train_labels)
            test_images = np.array(test_images).astype('float32') / 255.0
            test_labels = np.array(test_labels)
            
            # Split into training and validation sets
            x_train, x_val, y_train, y_val = train_test_split(
                train_images, train_labels, test_size=0.1, random_state=42
            )
            
            # Store the dataset
            self.datasets['usps'] = {
                'x_train': x_train,
                'y_train': y_train,
                'x_val': x_val,
                'y_val': y_val,
                'x_test': test_images,
                'y_test': test_labels
            }
            
            logger.info(f"USPS dataset loaded: {len(x_train)} training, {len(x_val)} validation, {len(test_images)} test samples")
            
        except Exception as e:
            logger.warning(f"Failed to load USPS dataset: {e}")
            logger.info("USPS dataset loading skipped. Consider manually downloading from Kaggle.")
            
    def download_svhn(self):
        """
        Download and prepare the SVHN dataset
        """
        logger.info("Downloading SVHN dataset...")
        
        # File paths
        svhn_path = os.path.join(self.data_dir, "svhn")
        os.makedirs(svhn_path, exist_ok=True)
        
        try:
            # Using TensorFlow Datasets
            import tensorflow_datasets as tfds
            
            logger.info("Loading SVHN dataset from TensorFlow Datasets...")
            svhn_train, svhn_test = tfds.load(
                "svhn_cropped", 
                split=['train', 'test'],
                as_supervised=True
            )
            
            # Process training data
            train_images = []
            train_labels = []
            
            logger.info("Processing SVHN training data...")
            for image, label in tfds.as_numpy(svhn_train):
                # Convert to grayscale and resize to 28x28
                gray = np.dot(image, [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                resized = cv2.resize(gray, (28, 28))
                train_images.append(resized)
                train_labels.append(label)
                
            # Process test data
            test_images = []
            test_labels = []
            
            logger.info("Processing SVHN test data...")
            for image, label in tfds.as_numpy(svhn_test):
                # Convert to grayscale and resize to 28x28
                gray = np.dot(image, [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                resized = cv2.resize(gray, (28, 28))
                test_images.append(resized)
                test_labels.append(label)
                
            train_images = np.array(train_images).astype('float32') / 255.0
            train_labels = np.array(train_labels)
            test_images = np.array(test_images).astype('float32') / 255.0
            test_labels = np.array(test_labels)
            
            # Split into training and validation sets
            x_train, x_val, y_train, y_val = train_test_split(
                train_images, train_labels, test_size=0.1, random_state=42
            )
            
            # Store the dataset
            self.datasets['svhn'] = {
                'x_train': x_train,
                'y_train': y_train,
                'x_val': x_val,
                'y_val': y_val,
                'x_test': test_images,
                'y_test': test_labels
            }
            
            logger.info(f"SVHN dataset loaded: {len(x_train)} training, {len(x_val)} validation, {len(test_images)} test samples")
            
        except Exception as e:
            logger.warning(f"Failed to load SVHN dataset: {e}")
            logger.info("SVHN dataset loading skipped. Will try to use other datasets.")
            
    def create_augmented_mnist(self):
        """
        Create augmented MNIST dataset for improved robustness
        """
        logger.info("Creating augmented MNIST dataset...")
        
        if 'mnist' not in self.datasets:
            logger.error("MNIST dataset not loaded. Cannot create augmented version.")
            return
        
        # Get the original MNIST data
        mnist_data = self.datasets['mnist']
        x_train = mnist_data['x_train']
        y_train = mnist_data['y_train']
        
        # Create an ImageDataGenerator for data augmentation
        datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            fill_mode='nearest'
        )
        
        # Create augmented samples
        augmented_images = []
        augmented_labels = []
        
        logger.info("Generating augmented samples...")
        
        # Create 2 augmented versions for each sample
        for i in range(len(x_train)):
            if i % 5000 == 0:
                logger.info(f"Augmenting sample {i}/{len(x_train)}")
                
            img = x_train[i].reshape(28, 28, 1)
            label = y_train[i]
            
            # Generate 2 augmented versions
            aug_iter = datagen.flow(np.expand_dims(img, 0), batch_size=1)
            for j in range(2):
                aug_img = aug_iter.next()[0].reshape(28, 28)
                augmented_images.append(aug_img)
                augmented_labels.append(label)
                
        # Convert to numpy arrays
        augmented_images = np.array(augmented_images)
        augmented_labels = np.array(augmented_labels)
        
        # Combine original and augmented data
        combined_images = np.vstack([x_train, augmented_images])
        combined_labels = np.concatenate([y_train, augmented_labels])
        
        # Split into training and validation sets
        x_train, x_val, y_train, y_val = train_test_split(
            combined_images, combined_labels, test_size=0.1, random_state=42
        )
        
        # Store the augmented dataset
        self.datasets['mnist_augmented'] = {
            'x_train': x_train,
            'y_train': y_train,
            'x_val': x_val,
            'y_val': y_val,
            'x_test': mnist_data['x_test'],  # Use original test set
            'y_test': mnist_data['y_test']
        }
        
        logger.info(f"Augmented MNIST dataset created: {len(x_train)} training samples")
        
    def combine_datasets(self, dataset_names=None):
        """
        Combine multiple datasets into a single dataset
        
        Args:
            dataset_names: List of dataset names to combine (default: all available)
        """
        if dataset_names is None:
            # Use all available datasets
            dataset_names = [name for name in self.available_datasets if name in self.datasets]
            
        logger.info(f"Combining datasets: {dataset_names}")
        
        if not dataset_names:
            logger.error("No datasets available to combine.")
            return
        
        # Initialize combined data
        combined_x_train = []
        combined_y_train = []
        combined_x_val = []
        combined_y_val = []
        combined_x_test = []
        combined_y_test = []
        
        # Combine datasets
        for name in dataset_names:
            if name in self.datasets:
                data = self.datasets[name]
                
                # Reshape to ensure consistent dimensions
                x_train = data['x_train'].reshape(-1, 28, 28)
                x_val = data['x_val'].reshape(-1, 28, 28)
                x_test = data['x_test'].reshape(-1, 28, 28)
                
                combined_x_train.append(x_train)
                combined_y_train.append(data['y_train'])
                combined_x_val.append(x_val)
                combined_y_val.append(data['y_val'])
                combined_x_test.append(x_test)
                combined_y_test.append(data['y_test'])
                
        # Concatenate arrays
        self.x_train = np.vstack(combined_x_train)
        self.y_train = np.concatenate(combined_y_train)
        self.x_val = np.vstack(combined_x_val)
        self.y_val = np.concatenate(combined_y_val)
        self.x_test = np.vstack(combined_x_test)
        self.y_test = np.concatenate(combined_y_test)
        
        # Reshape for CNN input (add channel dimension)
        self.x_train = self.x_train.reshape(-1, 28, 28, 1)
        self.x_val = self.x_val.reshape(-1, 28, 28, 1)
        self.x_test = self.x_test.reshape(-1, 28, 28, 1)
        
        # Convert labels to categorical
        self.y_train = to_categorical(self.y_train, self.num_classes)
        self.y_val = to_categorical(self.y_val, self.num_classes)
        self.y_test = to_categorical(self.y_test, self.num_classes)
        
        logger.info(f"Combined dataset created:")
        logger.info(f"Training data shape: {self.x_train.shape}, {self.y_train.shape}")
        logger.info(f"Validation data shape: {self.x_val.shape}, {self.y_val.shape}")
        logger.info(f"Test data shape: {self.x_test.shape}, {self.y_test.shape}")
        
    def prepare_data(self, use_datasets=None):
        """
        Download and prepare all datasets
        
        Args:
            use_datasets: List of dataset names to use (default: all available)
        """
        if use_datasets is None:
            use_datasets = self.available_datasets
            
        # Download MNIST dataset (required)
        self.download_mnist()
        
        # Optional datasets
        if 'usps' in use_datasets:
            try:
                self.download_usps()
            except Exception as e:
                logger.error(f"Error downloading USPS dataset: {e}")
                
        if 'svhn' in use_datasets:
            try:
                self.download_svhn()
            except Exception as e:
                logger.error(f"Error downloading SVHN dataset: {e}")
                
        if 'mnist_augmented' in use_datasets:
            try:
                self.create_augmented_mnist()
            except Exception as e:
                logger.error(f"Error creating augmented MNIST dataset: {e}")
                
        # Combine datasets
        self.combine_datasets(use_datasets)
        
    def build_model(self, learning_rate=0.001, architecture='advanced'):
        """
        Build and compile the CNN model for digit recognition
        
        Args:
            learning_rate: Learning rate for the optimizer
            architecture: Model architecture to use ('simple', 'advanced', or 'resnet')
        """
        if architecture == 'simple':
            # Simple CNN model
            model = Sequential([
                # First convolutional block
                Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=(28, 28, 1)),
                MaxPooling2D(pool_size=(2, 2)),
                
                # Second convolutional block
                Conv2D(64, (3, 3), padding='same', activation='relu'),
                MaxPooling2D(pool_size=(2, 2)),
                
                # Flatten and dense layers
                Flatten(),
                Dense(128, activation='relu'),
                Dropout(0.3),
                Dense(self.num_classes, activation='softmax')
            ])
            
        elif architecture == 'resnet':
            # Mini ResNet-like model
            inputs = Input(shape=(28, 28, 1))
            
            # First convolution block
            x = Conv2D(32, (3, 3), padding='same')(inputs)
            x = BatchNormalization()(x)
            x = tf.nn.relu(x)
            
            # First residual block
            shortcut = x
            x = Conv2D(32, (3, 3), padding='same')(x)
            x = BatchNormalization()(x)
            x = tf.nn.relu(x)
            x = Conv2D(32, (3, 3), padding='same')(x)
            x = BatchNormalization()(x)
            x = x + shortcut  # Skip connection
            x = tf.nn.relu(x)
            x = MaxPooling2D(pool_size=(2, 2))(x)
            
            # Second residual block
            shortcut = Conv2D(64, (1, 1), padding='same')(x)
            shortcut = BatchNormalization()(shortcut)
            
            x = Conv2D(64, (3, 3), padding='same')(x)
            x = BatchNormalization()(x)
            x = tf.nn.relu(x)
            x = Conv2D(64, (3, 3), padding='same')(x)
            x = BatchNormalization()(x)
            x = x + shortcut  # Skip connection
            x = tf.nn.relu(x)
            x = MaxPooling2D(pool_size=(2, 2))(x)
            
            # Final layers
            x = GlobalAveragePooling2D()(x)
            x = Dense(128, activation='relu')(x)
            x = Dropout(0.5)(x)
            outputs = Dense(self.num_classes, activation='softmax')(x)
            
            model = Model(inputs=inputs, outputs=outputs)
            
        else:  # advanced
            # Advanced CNN model with regularization
            model = Sequential([
                # First convolutional block
                Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=(28, 28, 1)),
                BatchNormalization(),
                Conv2D(32, (3, 3), padding='same', activation='relu'),
                BatchNormalization(),
                MaxPooling2D(pool_size=(2, 2)),
                Dropout(0.2),
                
                # Second convolutional block
                Conv2D(64, (3, 3), padding='same', activation='relu'),
                BatchNormalization(),
                Conv2D(64, (3, 3), padding='same', activation='relu'),
                BatchNormalization(),
                MaxPooling2D(pool_size=(2, 2)),
                Dropout(0.3),
                
                # Third convolutional block
                Conv2D(128, (3, 3), padding='same', activation='relu'),
                BatchNormalization(),
                Conv2D(128, (3, 3), padding='same', activation='relu'),
                BatchNormalization(),
                MaxPooling2D(pool_size=(2, 2)),
                Dropout(0.4),
                
                # Flatten and dense layers
                Flatten(),
                Dense(256, activation='relu'),
                BatchNormalization(),
                Dropout(0.5),
                Dense(self.num_classes, activation='softmax')
            ])
        
        # Compile the model
        optimizer = Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Print model summary
        model.summary()
        
        self.model = model
        return model
    
    def train_model(self, epochs=30, batch_size=64, data_augmentation=True):
        """
        Train the CNN model with data augmentation and callbacks
        
        Args:
            epochs: Number of epochs to train for
            batch_size: Batch size for training
            data_augmentation: Whether to use data augmentation
        
        Returns:
            History object with training metrics
        """
        if self.model is None:
            logger.info("Building default model...")
            self.build_model()
        
        # Set up callbacks
        checkpoint_path = os.path.join(self.models_dir, "digit_model_best.h5")
        callbacks = [
            ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                verbose=1,
                save_best_only=True,
                mode='max'
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                verbose=1,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Train with or without data augmentation
        if data_augmentation:
            logger.info("Training with data augmentation...")
            datagen = ImageDataGenerator(
                rotation_range=10,
                width_shift_range=0.1,
                height_shift_range=0.1,
                zoom_range=0.1,
                shear_range=0.1,
                fill_mode='nearest'
            )
            
            datagen.fit(self.x_train)
            
            # Train the model with data augmentation
            history = self.model.fit(
                datagen.flow(self.x_train, self.y_train, batch_size=batch_size),
                steps_per_epoch=len(self.x_train) // batch_size,
                epochs=epochs,
                validation_data=(self.x_val, self.y_val),
                callbacks=callbacks
            )
        else:
            logger.info("Training without data augmentation...")
            history = self.model.fit(
                self.x_train,
                self.y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(self.x_val, self.y_val),
                callbacks=callbacks
            )
        
        self.history = history
        return history
    
    def evaluate_model(self):
        """
        Evaluate the model on test data and display metrics
        
        Returns:
            Dictionary with evaluation metrics
        """
        # Load the best model from training
        best_model_path = os.path.join(self.models_dir, "digit_model_best.h5")
        if os.path.exists(best_model_path):
            logger.info(f"Loading best model from {best_model_path}")
            self.model = tf.keras.models.load_model(best_model_path)
        
        # Evaluate on test set
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=1)
        logger.info(f"Test loss: {loss:.4f}")
        logger.info(f"Test accuracy: {accuracy:.4f}")
        
        # Get predictions
        y_pred = self.model.predict(self.x_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(self.y_test, axis=1)
        
        # Calculate confusion matrix
        conf_mat = confusion_matrix(y_true_classes, y_pred_classes)
        
        # Generate classification report
        target_names = [str(i) for i in range(10)]
        class_report = classification_report(
            y_true_classes, 
            y_pred_classes, 
            target_names=target_names,
            output_dict=True
        )
        
        # Save evaluation results
        results = {
            'accuracy': float(accuracy),
            'loss': float(loss),
            'classification_report': class_report,
            'confusion_matrix': conf_mat.tolist()
        }
        
        with open(os.path.join(self.models_dir, 'digit_evaluation_results.json'), 'w') as f:
            json.dump(results, f, indent=4)
        
        # Return the evaluation metrics
        return results
    
    def plot_training_history(self):
        """
        Plot the training and validation accuracy and loss
        """
        if self.history is None:
            logger.info("No training history available.")
            return
        
        plt.figure(figsize=(12, 5))
        
        # Plot training & validation accuracy
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training')
        plt.plot(self.history.history['val_accuracy'], label='Validation')
        plt.title('Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Plot training & validation loss
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training')
        plt.plot(self.history.history['val_loss'], label='Validation')
        plt.title('Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.models_dir, 'digit_training_history.png'))
        plt.close()
        
        logger.info(f"Training history plot saved to {os.path.join(self.models_dir, 'digit_training_history.png')}")
    
    def visualize_predictions(self, num_samples=25):
        """
        Visualize model predictions on test samples
        
        Args:
            num_samples: Number of samples to visualize
        """
        # Get predictions for a subset of test data
        indices = np.random.choice(len(self.x_test), num_samples, replace=False)
        x_samples = self.x_test[indices]
        y_true = np.argmax(self.y_test[indices], axis=1)
        
        # Get model predictions
        y_pred = self.model.predict(x_samples)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Plot the results
        plt.figure(figsize=(15, 12))
        for i in range(num_samples):
            plt.subplot(5, 5, i+1)
            plt.imshow(x_samples[i].reshape(28, 28), cmap='gray')
            
            title_color = 'green' if y_true[i] == y_pred_classes[i] else 'red'
            plt.title(f"True: {y_true[i]}, Pred: {y_pred_classes[i]}", color=title_color)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.models_dir, 'digit_predictions_visualization.png'))
        plt.close()
        
        logger.info(f"Predictions visualization saved to {os.path.join(self.models_dir, 'digit_predictions_visualization.png')}")
    
    def visualize_confusion_matrix(self):
        """
        Visualize the confusion matrix
        """
        # Get predictions for the test data
        y_pred = self.model.predict(self.x_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(self.y_test, axis=1)
        
        # Calculate confusion matrix
        conf_mat = confusion_matrix(y_true_classes, y_pred_classes)
        
        # Create labels for the confusion matrix
        labels = [str(i) for i in range(10)]
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            conf_mat,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Digit')
        plt.xlabel('Predicted Digit')
        plt.tight_layout()
        plt.savefig(os.path.join(self.models_dir, 'digit_confusion_matrix.png'))
        plt.close()
        
        logger.info(f"Confusion matrix saved to {os.path.join(self.models_dir, 'digit_confusion_matrix.png')}")
    
    def save_model(self, filename=None):
        """
        Save the trained model and necessary metadata
        
        Args:
            filename: Custom filename for the model (optional)
        """
        if self.model is None:
            logger.error("No model to save.")
            return
        
        # Generate timestamp for versioning
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save the model
        if filename is None:
            model_path = os.path.join(self.models_dir, f"digit_model_{timestamp}.h5")
        else:
            model_path = os.path.join(self.models_dir, filename)
        
        self.model.save(model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Save optimized model for deployment
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        tflite_model = converter.convert()
        tflite_path = os.path.join(self.models_dir, f"digit_model_{timestamp}.tflite")
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        logger.info(f"TFLite model saved to {tflite_path}")
        
        # Create a 2x quantized version for even smaller size
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        quantized_tflite_model = converter.convert()
        quantized_tflite_path = os.path.join(self.models_dir, f"digit_model_quantized_{timestamp}.tflite")
        with open(quantized_tflite_path, 'wb') as f:
            f.write(quantized_tflite_model)
        logger.info(f"Quantized TFLite model saved to {quantized_tflite_path}")
        
        # Save class mapping
        mapping_path = os.path.join(self.models_dir, f"digit_class_mapping_{timestamp}.json")
        with open(mapping_path, 'w') as f:
            json.dump(self.class_mapping, f, indent=4)
        logger.info(f"Class mapping saved to {mapping_path}")
        
        # Save model configuration
        config_path = os.path.join(self.models_dir, f"digit_model_config_{timestamp}.json")
        model_config = {
            'model_name': f"digit_model_{timestamp}",
            'num_classes': self.num_classes,
            'input_shape': [28, 28, 1],
            'training_datasets': list(self.datasets.keys()),
            'timestamp': timestamp,
            'description': "Multi-dataset digit recognition model (0-9)"
        }
        with open(config_path, 'w') as f:
            json.dump(model_config, f, indent=4)
        logger.info(f"Model configuration saved to {config_path}")
        
    def load_model(self, model_path, mapping_path=None):
        """
        Load a previously saved model and mapping
        
        Args:
            model_path: Path to the saved model file
            mapping_path: Path to the class mapping file (optional)
        """
        # Load the model
        try:
            self.model = tf.keras.models.load_model(model_path)
            logger.info(f"Model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
        
        # Load the class mapping if provided
        if mapping_path and os.path.exists(mapping_path):
            try:
                with open(mapping_path, 'r') as f:
                    self.class_mapping = json.load(f)
                logger.info(f"Class mapping loaded from {mapping_path}")
            except Exception as e:
                logger.error(f"Error loading class mapping: {e}")
                # Generate a default class mapping (0-9)
                self.class_mapping = {str(i): str(i) for i in range(10)}
        else:
            # Generate a default class mapping (0-9)
            self.class_mapping = {str(i): str(i) for i in range(10)}
        
        return True
    
    def predict_digit(self, image_path=None, image=None):
        """
        Predict digit from an image file or numpy array
        
        Args:
            image_path: Path to image file (optional)
            image: Numpy array containing image data (optional)
            
        Returns:
            Predicted digit and confidence score
        """
        if self.model is None:
            logger.error("No model loaded.")
            return None, 0.0
        
        # Load image from file if provided
        if image_path and os.path.exists(image_path):
            try:
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            except Exception as e:
                logger.error(f"Error loading image: {e}")
                return None, 0.0
        
        if image is None:
            logger.error("No image provided.")
            return None, 0.0
        
        # Preprocess the image
        try:
            # Resize to 28x28
            image = cv2.resize(image, (28, 28))
            
            # Check if inversion is needed
            mean_pixel = np.mean(image)
            if mean_pixel > 128:
                image = 255 - image  # Invert if background is light
            
            # Normalize and reshape
            image = image.astype('float32') / 255.0
            image = image.reshape(1, 28, 28, 1)
            
            # Get prediction
            pred = self.model.predict(image)[0]
            class_idx = np.argmax(pred)
            confidence = float(pred[class_idx])
            
            # Get the digit from class mapping
            digit = self.class_mapping.get(str(class_idx), '?')
            
            return digit, confidence
            
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            return None, 0.0

def run_training(use_datasets=None, architecture='advanced', epochs=30, batch_size=64):
    """
    Run the full training pipeline
    
    Args:
        use_datasets: List of datasets to use ['mnist', 'usps', 'svhn', 'mnist_augmented']
        architecture: Model architecture to use ('simple', 'advanced', or 'resnet')
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    # Record start time
    start_time = time.time()
    
    # Create an instance of the trainer
    trainer = DigitCNNTrainer(base_path="./")
    
    # Download and prepare datasets
    logger.info(f"Preparing data with datasets: {use_datasets}")
    trainer.prepare_data(use_datasets)
    
    # Build the model with specified architecture
    logger.info(f"Building model with {architecture} architecture")
    trainer.build_model(learning_rate=0.001, architecture=architecture)
    
    # Train the model with data augmentation
    logger.info(f"Training model for {epochs} epochs with batch size {batch_size}")
    trainer.train_model(epochs=epochs, batch_size=batch_size, data_augmentation=True)
    
    # Evaluate the model
    logger.info("Evaluating model")
    evaluation = trainer.evaluate_model()
    
    # Generate visualizations
    trainer.plot_training_history()
    trainer.visualize_predictions()
    trainer.visualize_confusion_matrix()
    
    # Save the final model
    logger.info("Saving final model")
    trainer.save_model("digit_model_final.h5")
    
    # Record end time and calculate duration
    end_time = time.time()
    duration = end_time - start_time
    hours, remainder = divmod(duration, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    logger.info(f"Training completed in {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}")
    logger.info(f"Final test accuracy: {evaluation['accuracy']:.4f}")
    
    return trainer

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train a digit recognition model on multiple datasets')
    parser.add_argument('--datasets', nargs='+', choices=['mnist', 'usps', 'svhn', 'mnist_augmented'], default=['mnist', 'mnist_augmented'],
                        help='Datasets to use for training')
    parser.add_argument('--architecture', choices=['simple', 'advanced', 'resnet'], default='advanced',
                        help='Model architecture to use')
    parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training')
    
    args = parser.parse_args()
    
    # Run the training with provided arguments
    run_training(
        use_datasets=args.datasets,
        architecture=args.architecture,
        epochs=args.epochs,
        batch_size=args.batch_size
    )