from src.config import (
    BATCH_SIZE,
    DATASETS,
    DENSE_UNITS,
    DROPOUT_RATE,
    EPOCHS,
    FRAMEWORK,
    IMG_SIZE,
    LEARNING_RATE,
    MODEL_NAME,
    NUM_CLASSES,
    REPORTED_COLON_ACCURACY,
    REPORTED_LUNG_ACCURACY,
    REPORTED_RESULTS,
    VALIDATION_SPLIT,
    results_table,
)


def test_project_configuration():
    assert MODEL_NAME == "ResNet50"
    assert FRAMEWORK == "TensorFlow / Keras"
    assert IMG_SIZE == (224, 224)
    assert BATCH_SIZE == 32
    assert EPOCHS == 10
    assert LEARNING_RATE == 0.001
    assert NUM_CLASSES == 3
    assert VALIDATION_SPLIT == 0.2
    assert DENSE_UNITS == 256
    assert DROPOUT_RATE == 0.5


def test_datasets_and_reported_results():
    assert DATASETS == {
        "Lung": {"train": "Lung/train", "test": "Lung/test"},
        "Colon": {"train": "Colon/train", "test": "Colon/test"},
    }
    assert REPORTED_RESULTS == {"Lung": 0.96, "Colon": 0.93}
    assert REPORTED_LUNG_ACCURACY == 0.96
    assert REPORTED_COLON_ACCURACY == 0.93
    assert results_table() == ["| Lung | 96% |", "| Colon | 93% |"]
