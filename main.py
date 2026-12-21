"""Lung and Colon Cancer Detection using ResNet50.

Project details provided by Sandeep Kaur:
- Model: ResNet50
- Framework: TensorFlow / Keras
- Image size: 224 x 224
- Batch size: 32
- Epochs: 10
- Learning rate: 0.001
- Classification: 3 classes
- Reported lung classification accuracy: 96%
- Reported colon classification accuracy: 93%

Dataset layout:
    data/train/<class_name>/*.jpg
    data/validation/<class_name>/*.jpg
    data/test/<class_name>/*.jpg
"""

import json
from pathlib import Path

from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
NUM_CLASSES = 3
DATA_DIR = Path("data")
MODEL_PATH = Path("models/cancer_classifier.keras")
CLASSES_PATH = Path("models/classes.json")


def create_data_generators():
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.1,
    )
    validation_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_data = train_datagen.flow_from_directory(
        DATA_DIR / "train",
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )
    validation_data = validation_datagen.flow_from_directory(
        DATA_DIR / "validation",
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=list(train_data.class_indices.keys()),
    )
    test_data = test_datagen.flow_from_directory(
        DATA_DIR / "test",
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
        classes=list(train_data.class_indices.keys()),
    )
    return train_data, validation_data, test_data


def build_model():
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )
    base_model.trainable = False

    model = models.Sequential(
        [
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    train_data, validation_data, test_data = create_data_generators()

    if len(train_data.class_indices) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, found "
            f"{len(train_data.class_indices)}: {train_data.class_indices}"
        )

    model = build_model()
    model.summary()

    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=EPOCHS,
    )

    test_loss, test_accuracy = model.evaluate(test_data)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2%}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    classes = [
        class_name
        for class_name, _ in sorted(
            train_data.class_indices.items(), key=lambda item: item[1]
        )
    ]
    CLASSES_PATH.write_text(json.dumps(classes, indent=2))
    print(f"Model saved to {MODEL_PATH}")
    print(f"Classes saved to {CLASSES_PATH}: {classes}")
    return history


if __name__ == "__main__":
    main()
