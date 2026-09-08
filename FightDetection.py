 
FightDetection.ipynb
FightDetection.ipynb_
Fight Detection (MobileNetV2 Transfer Learning)
1. 📚 Libraries
Library Imports and Setup This section imports all necessary libraries from tensorflow, keras, and h5py for data handling. We'll also set up plotting for visualizations.


[ ]
# Install h5py and check TensorFlow version (already included in Colab)
# !pip install h5py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import h5py
import tensorflow as tf
import random
from google.colab import drive
drive.mount('/content/drive')

from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler

print(f"TensorFlow Version: {tf.__version__}")
Mounted at /content/drive
TensorFlow Version: 2.20.0
2. 📊 Data Loading, Preprocessing, and Balancing
This section focuses on loading the data from your H5 files, inspecting the class distribution, and then applying Random Over-Sampling to the training data to balance the classes.

2.1. Helper Function to Load H5 Data

We'll define a function to load the images and labels from the H5 files.


[ ]
def load_h5_data(file_path):
    """Loads images and labels from an H5 file."""
    try:
        with h5py.File(file_path, 'r') as f:
            # Assuming 'images' and 'labels' are the dataset names inside the H5
            images = f['images'][:]
            labels = f['labels'][:]
            print(f"Successfully loaded data from {file_path}")
            print(f"Images shape: {images.shape}")
            print(f"Labels shape: {labels.shape}")
            return images, labels
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

[ ]

# Define file paths (adjust these if your files are in a specific folder)
TRAIN_H5_PATH = "/content/drive/MyDrive/fight detection system/Datasets /train_data.h5"
TEST_H5_PATH = "/content/drive/MyDrive/fight detection system/Datasets /test_data.h5"

# Load the data
X_train_raw, y_train_raw = load_h5_data(TRAIN_H5_PATH)
X_test, y_test_raw = load_h5_data(TEST_H5_PATH)

# Check if data was loaded successfully (Crucial step in Colab)
if X_train_raw is None or X_test is None:
    print("FATAL ERROR: Could not load H5 files. Please ensure files are uploaded and paths are correct.")
    # Exit or raise error if data loading fails
    # raise SystemExit
Successfully loaded data from /content/drive/MyDrive/fight detection system/Datasets /train_data.h5
Images shape: (160, 15, 224, 224, 3)
Labels shape: (160,)
Successfully loaded data from /content/drive/MyDrive/fight detection system/Datasets /test_data.h5
Images shape: (40, 15, 224, 224, 3)
Labels shape: (40,)
2.2. Preprocessing

Test DataMobileNetV2 expects input images to be normalized between  0  and  1 . We also need to reserve a validation set from the loaded test data.


[ ]
# Constants based on typical MobileNetV2 input
NUM_CLASSES = len(np.unique(y_train_raw)) # Determine number of classes

classnames = ['Fight', 'Non Fight']

# 1. Normalize image data (Crucial for deep learning)
X_train_norm = X_train_raw / 255.0
X_test_norm = X_test / 255.0

# 2. One-hot encode labels (MobileNetV2 output)
y_train_cat = tf.keras.utils.to_categorical(y_train_raw, num_classes=NUM_CLASSES)
y_test_cat = tf.keras.utils.to_categorical(y_test_raw, num_classes=NUM_CLASSES)

print(f"\nTraining set size: {X_train_norm.shape[0]}")
print(f"Validation set size: {y_test_cat.shape[0]}")

Training set size: 160
Validation set size: 40
2.3. Visualize Label Distribution (Before Balancing)

A function to plot the class distribution before any balancing is applied to the training data.


[ ]
def plot_label_distribution(labels, title):
    """Plots the distribution of labels."""
    counts = pd.Series(labels).value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    counts.plot(kind='bar', color='skyblue')
    plt.title(title)
    plt.xlabel("Class Label")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.grid(axis='y', linestyle='--')
    plt.show()

[ ]
print("\n--- Label Distribution BEFORE Balancing (Training Set) ---")
# Use the raw labels (y_train_raw) for value counts
plot_label_distribution(y_train_raw, "Training Data Class Distribution (Before Balancing)")


[ ]
# Use the raw labels (y_train_raw) for value counts
plot_label_distribution(y_test_raw, "Testing Data Class Distribution")


[ ]
# visualize training examples

# The number of images to visualize
num_images_to_display = 24

# Select random indices from the image array
indices = np.random.choice(X_train_raw.shape[0], num_images_to_display)

# Visualize the images
plt.figure(figsize=(10,10))
for i in range(num_images_to_display):
    index = indices[i]
    label = y_train_raw[index]
    img_rgb = X_train_raw[index][0]
    # img_rgb = img[:, :, ::-1]
    plt.subplot(6,6,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow( img_rgb )
    plt.xlabel( classnames[label] )
plt.show()

3. 🧠 Model Creation, Training, and Visualization
This section sets up the MobileNetV2 model for transfer learning, configures data augmentation, and trains the model.

3.1. 🏗️ Model Architecture (CNN-LSTM Transfer Learning)

We will use MobileNetV2 as the feature extractor, wrapping it in a TimeDistributed layer to ensure it processes each of the 15 frames independently. The features from each frame are then fed into the LSTM layer, which learns the temporal dependencies.


[ ]

N_FRAMES = 15
TARGET_SIZE = (224, 224)
INPUT_SHAPE = (N_FRAMES, TARGET_SIZE[0], TARGET_SIZE[1], 3)
NUM_CLASSES = 2 # Fight (0) or No Fight (1)

# --- 2.1. Feature Extractor (MobileNetV2) ---
# Load the pre-trained MobileNetV2 base model, excluding the top classification layer
# We specify input_shape WITHOUT the batch and sequence dimension
mobilenet_base = tf.keras.applications.MobileNetV2(
    input_shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)

# Freeze the base convolutional layers for transfer learning
# This prevents the pre-trained weights from being destroyed early on
mobilenet_base.trainable = False

# --- 2.2. Sequence Model (TimeDistributed CNN + LSTM) ---
model = tf.keras.models.Sequential()

# 1. TimeDistributed Wrapper for the CNN
# This applies the entire mobilenet_base to EACH of the 15 frames
model.add(tf.keras.layers.TimeDistributed(mobilenet_base, input_shape=INPUT_SHAPE))

# 2. Add Classification Head to CNN Output
# GlobalAveragePooling2D reduces the 2D feature map output from MobileNetV2
# into a 1D feature vector for each frame.
model.add(tf.keras.layers.TimeDistributed(tf.keras.layers.GlobalAveragePooling2D()))
model.add(tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(512, activation='relu')))
model.add(tf.keras.layers.TimeDistributed(tf.keras.layers.Dropout(0.3))) # Dropout applied per-frame

# 3. LSTM Layer (The core of the sequence model)
# The LSTM takes the sequence of 512-dimensional features (15 frames)
# return_sequences=False is the default, meaning it outputs ONE vector
# representing the entire sequence for final classification.
model.add(tf.keras.layers.LSTM(256))
model.add(tf.keras.layers.Dropout(0.5))

# 4. Final Classification Layer
# Activation is 'softmax' because we are using Categorical Crossentropy loss
model.add(tf.keras.layers.Dense(NUM_CLASSES, activation='softmax'))


# --- 2.3. Compilation ---
LEARNING_RATE = 1e-4 # Use a low learning rate for transfer learning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n--- CNN-LSTM Model Summary ---")
model.summary()

3.3. Model Training

We'll use the augmented and balanced training data, along with callbacks for saving the best model and early stopping.


[ ]
# --- Visualize Training History ---
def plot_training_history(history):
    """Plots the training and validation loss and accuracy curves."""

    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

[ ]
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# --- Training Configuration ---
BATCH_SIZE = 2 # Batch size often needs to be smaller for sequence models due to memory
EPOCHS = 5
MODEL_PATH = "/content/drive/MyDrive/fight detection system/Models/best_cnn_lstm_model10.keras"

# --- Callbacks ---
# 1. Early Stopping: Stop training when validation loss stops improving
#early_stop = tf.keras.callbacks.EarlyStopping(
    #monitor='val_loss',
    #patience=5,
    #restore_best_weights=True
#)

# callbacks
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        min_delta=0.0005,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),
    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]


# Path to save model
#path_model = '/content/drive/MyDrive/AI-powered Video Surveillance system/Dev/Code/best_mobilenet_lstm_model.keras'


# 2. Model Checkpoint: Save the best model
#model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    #path_model,
    #monitor='val_loss',
    #save_best_only=True
#)

print("\n--- Starting Model Training ---")

# Train the model
history = model.fit(
    X_train_norm, y_train_cat,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_test_norm, y_test_cat),
    callbacks=callbacks,
    verbose=1
)

print("\n--- Training Complete ---")

plot_training_history(history)

4. ✅ Evaluation and Reporting
This section loads the best-performing model (saved during training) and uses the validation set (X_val_seq, y_val_cat) to generate detailed metrics, including a Classification Report and Confusion Matrix, which are essential for academic reporting.


[ ]
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# --- Load the Best Model ---
path_model = MODEL_PATH


try:
    final_model = tf.keras.models.load_model(path_model)
    print(f"\nSuccessfully loaded the best model from: {path_model}")
except Exception as e:
    # If the checkpoint failed or the file wasn't saved, use the last trained model instance
    final_model = model
    print("\nWARNING: Could not find checkpoint file. Using the last trained model instance.")


# --- 4.1. Final Evaluation ---
print("\n--- Evaluating Final Model on Validation Data ---")

# Evaluate the model on the validation set
loss, accuracy = final_model.evaluate(X_test_norm, y_test_cat, verbose=1)

print(f"\nVALIDATION SET RESULTS:")
print(f"Loss: {loss:.4f}")
print(f"Accuracy: {accuracy*100:.2f}%")


# --- 4.2. Detailed Metric Generation ---

# 1. Predict probabilities for the validation set
y_pred_probs = final_model.predict(X_test_norm)

# 2. Convert probabilities to class indices (0 or 1)
y_pred_classes = np.argmax(y_pred_probs, axis=1)

# 3. Convert one-hot encoded true labels back to class indices
y_true_classes = np.argmax(y_test_cat, axis=1)

# Define class names for clearer reporting
# Assuming 0 is 'Fight' and 1 is 'No Fight' based on your prompt
class_names = ['Fight (0)', 'No Fight (1)']

# 4. Generate Classification Report
print("\n--- Classification Report ---")
# The target_names helps label the rows clearly
print(classification_report(y_true_classes, y_pred_classes, target_names=class_names))

# 5. Generate Confusion Matrix
cm = confusion_matrix(y_true_classes, y_pred_classes)

plt.figure(figsize=(6, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix (Fight/No Fight)")
plt.show() #

7. 📝 Interpretation and Reporting of Results
This section outlines how to interpret the final evaluation metrics and visualizations (from Section 5 and 6) and how to communicate them effectively in a technical report or presentation.

Overall Accuracy: Start with the Final Validation Accuracy. This is the headline number that tells you the percentage of videos correctly classified..

Loss Curve Trend: Analyze the plot_training_history from Section 3. Did the validation loss continue to decrease, or did it flatline/increase (indicating potential overfitting)? Use this to justify the choice of Early Stopping.

F1-Scores for Class Balance: Look at the F1-Score in the Classification Report.

Since your problem is binary, compare the F1-Score for 'Fight (0)' and 'No Fight (1)'. If these scores are close, your model performs well on both classes.

If one score is significantly lower, it means the model is struggling with that specific category (e.g., struggling to detect "Fight" means low Recall for class 0).

Confusion Matrix Analysis:

True Positives (TP): The top-left (Fight classified as Fight) and bottom-right (No Fight classified as No Fight). These are your correct predictions.

False Positives (FP) & False Negatives (FN): The off-diagonal values are the errors. A high FP rate for 'Fight' means the model is prone to shouting "Fight!" when it's just a normal activity. A high FN rate for 'Fight' means the model is failing to detect actual fight events. Discuss the implication of the largest off-diagonal number.

Colab paid products
-
Cancel contracts here
