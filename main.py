"""Lung and Colon Cancer Detection using ResNet50.

Standalone training script provided by Sandeep Kaur.

Project details:
- Model: ResNet50
- Framework: TensorFlow / Keras
- Image size: 224 x 224
- Batch size: 32
- Epochs: 10
- Learning rate: 0.001
- Classification: 3 classes
- Reported lung classification accuracy: 96%
- Reported colon classification accuracy: 93%

Academic project only - not a medical device or diagnostic tool.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------------------------------
# 1. CONFIGURATION
# -------------------------------

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
NUM_CLASSES = 3

# Change these paths according to your dataset
DATASETS = {
    "Lung": {
        "train": "Lung/train",
        "test": "Lung/test",
    },
    "Colon": {
        "train": "Colon/train",
        "test": "Colon/test",
    },
}

# -------------------------------
# 2. DATA PREPROCESSING
# -------------------------------


def load_data(train_dir, test_dir):
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2,
    )

    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_data = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
    )

    val_data = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
    )

    test_data = test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    return train_data, val_data, test_data


# -------------------------------
# 3. BUILD RESNET50 MODEL
# -------------------------------


def build_model():
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )

    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    predictions = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# -------------------------------
# 4. TRAIN MODEL
# -------------------------------


def train_model(name, train_data, val_data):
    model = build_model()

    print(f"\nTraining {name} Cancer Detection Model")

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
    )

    model.save(f"{name.lower()}_cancer_model.keras")

    return model, history


# -------------------------------
# 5. EVALUATE MODEL
# -------------------------------


def evaluate_model(model, test_data, name):
    loss, accuracy = model.evaluate(test_data)

    print(f"\n{name} Test Accuracy: {accuracy * 100:.2f}%")
    print(f"{name} Test Loss: {loss:.4f}")

    test_data.reset()

    predictions = model.predict(test_data)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_data.classes

    print("\nClassification Report:")
    print(
        classification_report(
            true_classes,
            predicted_classes,
            target_names=list(test_data.class_indices.keys()),
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(true_classes, predicted_classes))

    return accuracy


# -------------------------------
# 6. PLOT TRAINING RESULTS
# -------------------------------


def plot_results(history, name):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Training")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.title(f"{name} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Training")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.title(f"{name} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()


# -------------------------------
# 7. RUN BOTH PROJECTS
# -------------------------------

if __name__ == "__main__":
    for name, paths in DATASETS.items():
        print(f"\nStarting {name} Cancer Detection")

        train_data, val_data, test_data = load_data(
            paths["train"],
            paths["test"],
        )

        model, history = train_model(name, train_data, val_data)
        accuracy = evaluate_model(model, test_data, name)
        plot_results(history, name)

    print("\nBoth Cancer Detection Models Completed!")
