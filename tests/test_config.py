from src.config import (
    BATCH_SIZE,
    EPOCHS,
    IMAGE_SIZE,
    LEARNING_RATE,
    MODEL_NAME,
    NUM_CLASSES,
    REPORTED_COLON_ACCURACY,
    REPORTED_LUNG_ACCURACY,
)


def test_project_configuration():
    assert MODEL_NAME == "ResNet50"
    assert IMAGE_SIZE == (224, 224)
    assert BATCH_SIZE == 32
    assert EPOCHS == 10
    assert LEARNING_RATE == 0.001
    assert NUM_CLASSES == 3
    assert REPORTED_LUNG_ACCURACY == 0.96
    assert REPORTED_COLON_ACCURACY == 0.93
