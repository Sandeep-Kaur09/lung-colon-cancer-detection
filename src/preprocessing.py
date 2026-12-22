"""Image loading and data-generator helpers.

The generator settings follow Sandeep Kaur's original code:
ResNet50 ``preprocess_input``, rotation 20 degrees, zoom 0.2,
horizontal flip, and a 20% validation split from the training folder.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from src.config import BATCH_SIZE, IMG_SIZE, VALIDATION_SPLIT


def load_image(path, size=IMG_SIZE):
    """Load one RGB image, resize it, and scale pixels to the 0-1 range."""
    with Image.open(path) as image:
        resized = image.convert("RGB").resize(size)
        return np.asarray(resized, dtype=np.float32) / 255.0


def prepare_image_for_model(path, size=IMG_SIZE):
    """Prepare one image exactly as the ResNet50 model expects it.

    Training used Keras ResNet50 ``preprocess_input`` on 0-255 pixels, so
    prediction applies the same preprocessing instead of 0-1 scaling.
    """
    from tensorflow.keras.applications.resnet50 import preprocess_input

    with Image.open(path) as image:
        resized = image.convert("RGB").resize(size)
        array = np.asarray(resized, dtype=np.float32)
    return preprocess_input(np.expand_dims(array, axis=0))


def discover_classes(root):
    """Return sorted class-folder names below a dataset directory."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    classes = sorted(path.name for path in root.iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"No class folders found in: {root}")
    return classes


def load_data(train_dir, test_dir, batch_size=BATCH_SIZE):
    """Create training, validation, and test generators.

    This is the ``load_data`` function from Sandeep's code, kept in a module
    so training, evaluation, and tests can reuse it.
    """
    from tensorflow.keras.applications.resnet50 import preprocess_input
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=VALIDATION_SPLIT,
    )
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_data = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
    )
    val_data = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
    )
    test_data = test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    return train_data, val_data, test_data
