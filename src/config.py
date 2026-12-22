"""Central configuration for the Lung and Colon Cancer Detection project.

All values below are the project details provided by Sandeep Kaur.
"""

MODEL_NAME = "ResNet50"
FRAMEWORK = "TensorFlow / Keras"
IMG_SIZE = (224, 224)
IMAGE_SIZE = IMG_SIZE  # Backwards-compatible alias
INPUT_SHAPE = (224, 224, 3)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
NUM_CLASSES = 3
VALIDATION_SPLIT = 0.2
DENSE_UNITS = 256
DROPOUT_RATE = 0.5

# Dataset folders used in Sandeep's original training code. The dataset itself
# is not stored in this private repository; use only data you are licensed to use.
DATASETS = {
    "Lung": {"train": "Lung/train", "test": "Lung/test"},
    "Colon": {"train": "Colon/train", "test": "Colon/test"},
}

# Results reported by Sandeep Kaur for her project runs.
# These are academic project results, not clinical performance claims.
REPORTED_RESULTS = {
    "Lung": 0.96,
    "Colon": 0.93,
}
REPORTED_LUNG_ACCURACY = REPORTED_RESULTS["Lung"]
REPORTED_COLON_ACCURACY = REPORTED_RESULTS["Colon"]


def results_table():
    """Return the reported results as Markdown table rows."""
    return [
        f"| {name} | {accuracy:.0%} |"
        for name, accuracy in REPORTED_RESULTS.items()
    ]
