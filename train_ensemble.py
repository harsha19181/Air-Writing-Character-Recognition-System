import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.utils import to_categorical
import numpy as np
import os

print("Starting Ensemble CNN Training Process...")

# 1. Load Data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Reshape and normalize
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1).astype('float32') / 255.0

# One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Create models directory if it doesn't exist
if not os.path.exists("models"):
    os.makedirs("models")

# We will train 10 models
NUM_MODELS = 10
EPOCHS_PER_MODEL = 5 # Reduced epochs since we have 10 models for an ensemble
BATCH_SIZE = 64

for i in range(NUM_MODELS):
    print(f"\n--- Training Model {i+1}/{NUM_MODELS} ---")
    
    # 2. Data Augmentation (Slightly different random seed for diversity if possible, though datagen does it randomly)
    datagen = ImageDataGenerator(
        rotation_range=20,       # Randomly rotate images up to 20 degrees
        zoom_range=0.20,         # Randomly zoom image
        width_shift_range=0.20,  # Randomly shift images horizontally
        height_shift_range=0.20, # Randomly shift images vertically
        shear_range=0.20         # Randomly apply shearing
    )
    datagen.fit(x_train)

    # 3. Model Architecture
    model = Sequential()
    
    # Block 1
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))
    model.add(BatchNormalization())
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    
    # Block 2
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(BatchNormalization())
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    
    # Classification Block
    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(10, activation='softmax'))
    
    # 4. Compile Model
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    # 5. Callbacks
    learning_rate_reduction = ReduceLROnPlateau(monitor='val_accuracy', 
                                                patience=2, 
                                                verbose=1, 
                                                factor=0.5, 
                                                min_lr=0.00001)
    
    early_stopping = EarlyStopping(monitor='val_accuracy', 
                                   patience=3, 
                                   verbose=1, 
                                   restore_best_weights=True)
    
    # 6. Train Model
    print(f"Training ensemble model {i} with data augmentation...")
    model.fit(
        datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
        epochs=EPOCHS_PER_MODEL,
        validation_data=(x_test, y_test),
        verbose=1,
        steps_per_epoch=x_train.shape[0] // BATCH_SIZE,
        callbacks=[learning_rate_reduction, early_stopping]
    )
    
    # 7. Evaluate and Save
    score = model.evaluate(x_test, y_test, verbose=0)
    print(f"Model {i} Test Loss: {score[0]:.4f}")
    print(f"Model {i} Test Accuracy: {score[1]:.4f}")
    
    model_path = os.path.join("models", f"ensemble_model_{i}.h5")
    model.save(model_path)
    print(f"Model saved successfully as '{model_path}'!")

print("\n--- All 10 ensemble models trained and saved successfully! ---")
