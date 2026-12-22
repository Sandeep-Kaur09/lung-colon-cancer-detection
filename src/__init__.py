"""Lung and Colon Cancer Detection package.

Configuration values are safe to import without TensorFlow installed.
Model, preprocessing-generator, training, and plotting functions import
their heavy dependencies only when called.
"""

from src.config import (
    BATCH_SIZE,
    DATASETS,
    EPOCHS,
    IMG_SIZE,
    LEARNING_RATE,
    MODEL_NAME,
    NUM_CLASSES,
    REPORTED_RESULTS,
)

__all__ = [
    "BATCH_SIZE",
    "DATASETS",
    "EPOCHS",
    "IMG_SIZE",
    "LEARNING_RATE",
    "MODEL_NAME",
    "NUM_CLASSES",
    "REPORTED_RESULTS",
]
